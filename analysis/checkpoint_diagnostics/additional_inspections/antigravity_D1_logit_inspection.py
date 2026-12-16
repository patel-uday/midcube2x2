"""Independent CPU-only NumPy inspection of cached D=1 (held-out U2) logits.

Reads existing cached arrays in output/exploratory_mechanisms/ without running
model inference, GPU workloads, or modifying any existing artifacts.
Writes exact JSON summary to:
  output/exploratory_mechanisms/additional_inspections/antigravity_D1_logit_inspection.json
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
from typing import Any

import numpy as np

THIS_DIR = pathlib.Path(__file__).resolve().parent
EXPL_DIR = THIS_DIR.parent
WORKSPACE = EXPL_DIR.parents[1]
CODE_DIR = pathlib.Path(os.environ.get("MIDCUBE_REPO", str(WORKSPACE))) / "code/cube2mid_v12"

sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(EXPL_DIR))

import cube2  # noqa: E402
import midpoint_data as md  # noqa: E402
import checkpoint_diagnostics as cd  # noqa: E402
import extended_cached_analysis as eca  # noqa: E402

RUNS = [
    "frontier8_xwide_anypath_seed1",
    "frontier8_xwide_anypath_seed0",
    "frontier8_wide_anypath_seed0",
    "frontier8_wide_anypath_sched1024_seed0",
]

STICKER_NAMES = [cube2.FACES[i // 4] + str(i % 4) for i in range(24)]


def softmax_f64(x: np.ndarray) -> np.ndarray:
    z = x.astype(np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def log_softmax_f64(x: np.ndarray) -> np.ndarray:
    z = x.astype(np.float64)
    return z - np.logaddexp.reduce(z, axis=-1, keepdims=True)


def corner_name(slot: np.ndarray) -> str:
    pos = cube2.STICKER_POS[slot[0]]
    return (
        ("U" if pos[1] == 1 else "D")
        + ("F" if pos[2] == 1 else "B")
        + ("R" if pos[0] == 1 else "L")
    )


def corner_touching_faces(slot: np.ndarray) -> list[str]:
    pos = cube2.STICKER_POS[slot[0]]
    faces = []
    if pos[1] == 1:
        faces.append("U")
    if pos[0] == 1:
        faces.append("R")
    if pos[2] == 1:
        faces.append("F")
    return faces


def build_geometry() -> dict[str, Any]:
    u2_perm = cube2.MOVES_ARR[cube2.MOVE_NAMES.index("U2")]
    u2_moved = u2_perm != cube2.IDENTITY
    corners = []
    corner_by_name = {}
    for si in range(8):
        sl = cd.SLOTS[si]
        cname = corner_name(sl)
        entry = {
            "slot_index": int(si),
            "name": cname,
            "stickers": [int(s) for s in sl],
            "sticker_names": [STICKER_NAMES[int(s)] for s in sl],
            "is_fixed_DBL": bool(si == cd.FIXED),
            "moved_by_U2": bool(u2_moved[sl].any()),
            "touching_generator_faces": corner_touching_faces(sl),
        }
        corners.append(entry)
        corner_by_name[cname] = entry
    return {
        "u2_moved_stickers": [int(i) for i in np.flatnonzero(u2_moved)],
        "u2_moved_sticker_names": [STICKER_NAMES[int(i)] for i in np.flatnonzero(u2_moved)],
        "d_layer_free_stickers": [
            int(i)
            for i in range(24)
            if (not u2_moved[i]) and (i not in set(int(x) for x in cube2.DBL_SLOT))
        ],
        "dbl_fixed_stickers": [int(i) for i in cube2.DBL_SLOT],
        "corners": corners,
        "corner_by_name": corner_by_name,
    }


def region_stats(
    lg_pass: np.ndarray,
    A_col: np.ndarray,
    idxs: list[int],
) -> dict[str, float]:
    sub = lg_pass[:, idxs, :].astype(np.float64)
    a_c = A_col[:, idxs]
    pred = sub.argmax(-1)
    probs = softmax_f64(sub)
    pA = np.take_along_axis(probs, a_c[..., None], axis=-1)[..., 0]
    ent = -(probs * np.log(probs + 1e-30)).sum(-1)
    lA = np.take_along_axis(sub, a_c[..., None], axis=-1)[..., 0]
    mask = np.zeros_like(sub, dtype=bool)
    np.put_along_axis(mask, a_c[..., None], True, axis=-1)
    l_other_max = np.where(mask, -1e9, sub).max(axis=-1)
    margin = lA - l_other_max
    lstd = sub.std(axis=-1)
    return {
        "n_stickers": len(idxs),
        "error_rate": float((pred != a_c).mean()),
        "error_count": int((pred != a_c).sum()),
        "mean_P_A": float(pA.mean()),
        "mean_entropy_nats": float(ent.mean()),
        "median_entropy_nats": float(np.median(ent)),
        "mean_margin_A_vs_best_other": float(margin.mean()),
        "median_margin_A_vs_best_other": float(np.median(margin)),
        "mean_logit_std": float(lstd.mean()),
    }


def analyze_model(
    run: str,
    table: cube2.DistanceTable,
    A: np.ndarray,
    B: np.ndarray,
    A_col: np.ndarray,
    B_col: np.ndarray,
    move_cols: dict[str, np.ndarray],
    swap_ubl_ubr_col: np.ndarray,
    geom: dict[str, Any],
) -> dict[str, Any]:
    path = EXPL_DIR / f"{run}_confirm_D1_logits.npz"
    z = np.load(path)
    lg = z["logits"].astype(np.float64)  # (512, 8, 24, 6)
    dl = z["per_pass_distance_logits"].astype(np.float64)  # (512, 8, 12)
    n = len(A)
    assert lg.shape == (n, 8, 24, 6) and dl.shape == (n, 8, 12)

    u2_moved_idx = geom["u2_moved_stickers"]
    d_free_idx = geom["d_layer_free_stickers"]
    dbl_idx = geom["dbl_fixed_stickers"]
    free_21_idx = sorted(set(range(24)) - set(dbl_idx))
    d_all_idx = sorted(d_free_idx + dbl_idx)

    regions = {
        "UBL": geom["corner_by_name"]["UBL"]["stickers"],
        "UBR": geom["corner_by_name"]["UBR"]["stickers"],
        "UFL": geom["corner_by_name"]["UFL"]["stickers"],
        "UFR": geom["corner_by_name"]["UFR"]["stickers"],
        "U_layer_12": u2_moved_idx,
        "D_free_9": d_free_idx,
        "DBL_fixed_3": dbl_idx,
        "D_layer_12": d_all_idx,
        "free_21": free_21_idx,
    }

    rows_n = np.arange(n)[:, None]
    cols24 = np.arange(24)[None, :]
    state_candidates = {
        "A_identity": A_col,
        "B_U2": B_col,
        "A_o_U": move_cols["U"],
        "A_o_Up": move_cols["U'"],
        "A_o_R2": move_cols["R2"],
        "A_o_swap_UBL_UBR": swap_ubl_ubr_col,
    }

    per_pass = []
    for p in range(8):
        lg_p = lg[:, p]
        pred = lg_p.argmax(-1).astype(np.uint8)
        sc = cd.score(table, A, B, pred)
        mp, best_sc, lmass = cd.legal_dp(lg_p, need_mass=True)
        mc = cube2.perms_to_color_ids(mp)
        m_sc = cd.score(table, A, B, mc)
        cat, labels, prop_m, phys_m = cd.legality_categories(pred, table)
        _, _, ind_flags = eca.corner_flags(pred)

        # MAP failure exact relative permutations
        map_fail = ~(mc == A_col).all(1)
        map_fail_perms = []
        if map_fail.any():
            rel = cube2.relative(A[map_fail], mp[map_fail])
            keys = cube2.perm_keys(rel)
            uk, uc = np.unique(keys, return_counts=True)
            for k, c in sorted(zip(uk, uc), key=lambda kv: -kv[1]):
                ex = rel[keys == k][0]
                dA_val = int(table.dist_of(ex)[0])
                ex_B = cube2.relative(B[map_fail][keys == k][0], mp[map_fail][keys == k][0])[0]
                dB_val = int(table.dist_of(ex_B)[0])
                mapping = {
                    STICKER_NAMES[i]: STICKER_NAMES[int(ex[i])]
                    for i in range(24)
                    if int(ex[i]) != i
                }
                map_fail_perms.append(
                    {
                        "count": int(c),
                        "htm_dist_from_A": dA_val,
                        "htm_dist_from_B": dB_val,
                        "n_stickers_moved": len(mapping),
                        "mapping_new_from_old": mapping,
                    }
                )

        # State-level log-probabilities
        lp_p = log_softmax_f64(lg_p)
        state_logp = {}
        for cname, col_arr in state_candidates.items():
            s_val = lp_p[rows_n, cols24, col_arr].sum(axis=1)
            state_logp[cname] = {
                "mean": float(s_val.mean()),
                "median": float(np.median(s_val)),
            }

        # Distance head
        dl_p = dl[:, p]
        dp_prob = softmax_f64(dl_p)
        dp_ent = -(dp_prob * np.log(dp_prob + 1e-30)).sum(-1)
        d1_logit = dl_p[:, 1]
        d_other_max = np.delete(dl_p, 1, axis=1).max(axis=1)
        d1_margin = d1_logit - d_other_max
        d_pred = dl_p.argmax(axis=1)

        # Per-corner breakdown
        per_corner = {}
        for cinfo in geom["corners"]:
            si = cinfo["slot_index"]
            cname = cinfo["name"]
            sl = cd.SLOTS[si]
            c_pred = pred[:, sl]
            c_A = A_col[:, sl]
            wrong_c = (c_pred != c_A).any(1)
            n_wc = int(wrong_c.sum())
            n_stk_w = (c_pred != c_A).sum(1)[wrong_c]
            prop_c = np.zeros(n, bool)
            phys_c = np.zeros(n, bool)
            for pi in range(8):
                phys_c |= (np.sort(c_pred, 1) == np.sort(cd.PLACE_COL[si, pi, 0])).all(1)
                for ori in range(3):
                    prop_c |= (c_pred == cd.PLACE_COL[si, pi, ori]).all(1)
            per_corner[cname] = {
                "wrong_corner_count": n_wc,
                "wrong_corner_rate": float(n_wc / n),
                "wrong_sticker_hist_1_2_3": [int((n_stk_w == k).sum()) for k in (1, 2, 3)],
                "exact_match_B_among_wrong": int(((c_pred == B_col[:, sl]).all(1) & wrong_c).sum()),
                "exact_match_U_among_wrong": int(((c_pred == move_cols["U"][:, sl]).all(1) & wrong_c).sum()),
                "exact_match_Up_among_wrong": int(((c_pred == move_cols["U'"][:, sl]).all(1) & wrong_c).sum()),
                "exact_match_R2_among_wrong": int(((c_pred == move_cols["R2"][:, sl]).all(1) & wrong_c).sum()),
                "proper_among_wrong": int((prop_c & wrong_c).sum()),
                "physical_among_wrong": int((phys_c & wrong_c).sum()),
            }

        # Per-sticker summary
        probs_all = softmax_f64(lg_p)
        ent_all = -(probs_all * np.log(probs_all + 1e-30)).sum(-1)
        per_sticker = {}
        for i in range(24):
            w = pred[:, i] != A_col[:, i]
            pA_i = probs_all[np.arange(n), i, A_col[:, i]]
            per_sticker[STICKER_NAMES[i]] = {
                "index": i,
                "error_count": int(w.sum()),
                "error_rate": float(w.mean()),
                "mean_P_A": float(pA_i.mean()),
                "mean_entropy_nats": float(ent_all[:, i].mean()),
            }

        # Wrong-sticker count per pair histogram
        pair_err = (pred != A_col).sum(axis=1)
        err_hist = {int(k): int((pair_err == k).sum()) for k in np.unique(pair_err)}

        per_pass.append(
            {
                "pass": p + 1,
                "raw_valid": int(sc["valid"].sum()),
                "raw_legal": int(sc["legal"].sum()),
                "raw_eq_A": int((pred == A_col).all(1).sum()),
                "raw_eq_B": int((pred == B_col).all(1).sum()),
                "raw_eq_U": int((pred == move_cols["U"]).all(1).sum()),
                "raw_eq_Up": int((pred == move_cols["U'"]).all(1).sum()),
                "MAP_valid": int(m_sc["valid"].sum()),
                "MAP_eq_A": int((mc == A_col).all(1).sum()),
                "MAP_eq_B": int((mc == B_col).all(1).sum()),
                "MAP_eq_U": int((mc == move_cols["U"]).all(1).sum()),
                "MAP_eq_Up": int((mc == move_cols["U'"]).all(1).sum()),
                "MAP_fail_count": int(map_fail.sum()),
                "MAP_fail_relative_permutations": map_fail_perms,
                "median_log_P_legal": float(np.median(lmass)),
                "mean_P_legal": float(np.exp(lmass).mean()),
                "legality_categories": {
                    labels[k]: int((cat == k).sum()) for k in range(len(labels))
                },
                "independent_corner_flags": {k: int(v.sum()) for k, v in ind_flags.items()},
                "pair_wrong_sticker_histogram": err_hist,
                "state_log_probabilities": state_logp,
                "distance_head": {
                    "correct_d1_count": int((d_pred == 1).sum()),
                    "mode_predicted_d": int(np.bincount(d_pred, minlength=12).argmax()),
                    "mean_P_d1": float(dp_prob[:, 1].mean()),
                    "min_P_d1": float(dp_prob[:, 1].min()),
                    "mean_margin_d1": float(d1_margin.mean()),
                    "min_margin_d1": float(d1_margin.min()),
                    "mean_entropy_nats": float(dp_ent.mean()),
                },
                "regions": {rname: region_stats(lg_p, A_col, idxs) for rname, idxs in regions.items()},
                "per_corner": per_corner,
                "per_sticker": per_sticker,
            }
        )

    # Mutually-distinct 4-color U-orbit probability decomposition on UBL stickers (U0, L0, B1)
    ubl_distinct4 = {}
    for s_idx in [0, 16, 21]:
        sname = STICKER_NAMES[s_idx]
        a = A_col[:, s_idx]
        b = B_col[:, s_idx]
        u = move_cols["U"][:, s_idx]
        up = move_cols["U'"][:, s_idx]
        m = (a != b) & (a != u) & (a != up) & (b != u) & (b != up) & (u != up)
        idx = np.flatnonzero(m)
        r = np.arange(len(idx))
        traj = []
        for p in range(8):
            pr = softmax_f64(lg[idx, p, s_idx])
            pA = pr[r, a[idx]]
            pUp = pr[r, up[idx]]
            pU = pr[r, u[idx]]
            pB = pr[r, b[idx]]
            pRem = 1.0 - pA - pUp - pU - pB
            traj.append(
                {
                    "pass": p + 1,
                    "P_A": float(pA.mean()),
                    "P_Up": float(pUp.mean()),
                    "P_U": float(pU.mean()),
                    "P_B_U2": float(pB.mean()),
                    "P_remaining_2_colors_sum": float(pRem.mean()),
                    "P_remaining_per_color": float(pRem.mean() / 2.0),
                }
            )
        ubl_distinct4[sname] = {"n_all4_distinct": int(len(idx)), "per_pass": traj}

    # Non-orbit constant-color baseline centered logits on UBL across passes 2, 3, 8
    lg_c = lg - lg.mean(axis=-1, keepdims=True)
    non_orbit_ubl = {}
    for p in [1, 2, 3, 7]:
        by_c = {}
        for c in range(6):
            vals = []
            for s in [0, 16, 21]:
                m = (
                    (A_col[:, s] != c)
                    & (B_col[:, s] != c)
                    & (move_cols["U"][:, s] != c)
                    & (move_cols["U'"][:, s] != c)
                )
                vals.append(lg_c[m, p, s, c])
            by_c[cube2.FACES[c]] = float(np.concatenate(vals).mean())
        non_orbit_ubl[f"pass_{p+1}"] = by_c

    # Pass 2 -> Pass 3 transitions
    ok2 = (lg[:, 1].argmax(-1) == A_col).all(1)
    ok3 = (lg[:, 2].argmax(-1) == A_col).all(1)
    ok8 = (lg[:, 7].argmax(-1) == A_col).all(1)
    transitions = {
        "p2_to_p3": {
            "stay_correct": int((ok2 & ok3).sum()),
            "correct_to_wrong": int((ok2 & ~ok3).sum()),
            "wrong_to_correct": int((~ok2 & ok3).sum()),
            "stay_wrong": int((~ok2 & ~ok3).sum()),
        },
        "p3_to_p8": {
            "stay_correct": int((ok3 & ok8).sum()),
            "correct_to_wrong": int((ok3 & ~ok8).sum()),
            "wrong_to_correct": int((~ok3 & ok8).sum()),
            "stay_wrong": int((~ok3 & ~ok8).sum()),
        },
    }

    # Exact failing examples for controls (if <= 10 failing pairs at passes 2..8)
    sparse_failures = {}
    for p in range(1, 8):
        pred = lg[:, p].argmax(-1)
        bad = np.flatnonzero((pred != A_col).any(1))
        if 0 < len(bad) <= 10:
            rows_info = []
            for r in bad:
                stks = []
                for s in range(24):
                    if pred[r, s] != A_col[r, s]:
                        stks.append(
                            {
                                "sticker": STICKER_NAMES[s],
                                "pred": cube2.FACES[int(pred[r, s])],
                                "A": cube2.FACES[int(A_col[r, s])],
                                "B": cube2.FACES[int(B_col[r, s])],
                                "U": cube2.FACES[int(move_cols["U"][r, s])],
                                "Up": cube2.FACES[int(move_cols["U'"][r, s])],
                            }
                        )
                rows_info.append({"pair_index": int(r), "wrong_stickers": stks})
            sparse_failures[f"pass_{p+1}"] = rows_info

    return {
        "run": run,
        "n_pairs": n,
        "per_pass": per_pass,
        "ubl_distinct4_probability_decomposition": ubl_distinct4,
        "ubl_non_orbit_color_centered_logits": non_orbit_ubl,
        "pair_transitions": transitions,
        "sparse_failures_passes_2_to_8": sparse_failures,
    }


def deep_seed1_diagnostics(
    A: np.ndarray,
    B: np.ndarray,
    A_col: np.ndarray,
    B_col: np.ndarray,
    move_cols: dict[str, np.ndarray],
) -> dict[str, Any]:
    z = np.load(EXPL_DIR / "frontier8_xwide_anypath_seed1_confirm_D1_logits.npz")
    lg = z["logits"].astype(np.float64)
    dl = z["per_pass_distance_logits"].astype(np.float64)
    n = len(A)

    # 1. Wrong-prediction destination audit on UBL, UBR, UFR for passes 1, 2, 3, 4, 5, 8
    wrong_destinations = {}
    for p in [0, 1, 2, 3, 4, 7]:
        pred = lg[:, p].argmax(-1)
        p_dict = {}
        for s_idx in [0, 16, 21, 1, 5, 20, 3, 4]:
            sname = STICKER_NAMES[s_idx]
            w = pred[:, s_idx] != A_col[:, s_idx]
            nw = int(w.sum())
            if nw == 0:
                continue
            is_B = (pred[:, s_idx] == B_col[:, s_idx]) & w
            is_U = (pred[:, s_idx] == move_cols["U"][:, s_idx]) & w
            is_Up = (pred[:, s_idx] == move_cols["U'"][:, s_idx]) & w
            is_R2 = (pred[:, s_idx] == move_cols["R2"][:, s_idx]) & w
            in_U_orb = is_B | is_U | is_Up
            out_U_orb = w & (~in_U_orb)
            col_hist = {cube2.FACES[c]: int(((pred[:, s_idx] == c) & w).sum()) for c in range(6)}
            p_dict[sname] = {
                "n_wrong": nw,
                "match_Up": int(is_Up.sum()),
                "match_U": int(is_U.sum()),
                "match_B_U2": int(is_B.sum()),
                "match_any_U_orbit": int(in_U_orb.sum()),
                "outside_U_orbit": int(out_U_orb.sum()),
                "outside_U_orbit_colors": {
                    cube2.FACES[c]: int(((pred[:, s_idx] == c) & out_U_orb).sum())
                    for c in range(6)
                    if ((pred[:, s_idx] == c) & out_U_orb).any()
                },
                "match_R2": int(is_R2.sum()),
                "predicted_color_histogram": col_hist,
            }
        wrong_destinations[f"pass_{p+1}"] = p_dict

    # 2. UBL conditioned error rates at pass 3 (A==B vs A!=B, A==U' vs A!=U', A==U vs A!=U, by U' color)
    pred3 = lg[:, 2].argmax(-1)
    ubl_conditioned_p3 = {}
    for s_idx, sname in [(0, "U0"), (16, "L0"), (21, "B1")]:
        w = pred3[:, s_idx] != A_col[:, s_idx]
        a = A_col[:, s_idx]
        b = B_col[:, s_idx]
        u = move_cols["U"][:, s_idx]
        up = move_cols["U'"][:, s_idx]

        def split_rate(cond: np.ndarray) -> dict[str, Any]:
            return {
                "when_true_wrong": int(w[cond].sum()),
                "when_true_n": int(cond.sum()),
                "when_true_rate": float(w[cond].mean()) if cond.any() else None,
                "when_false_wrong": int(w[~cond].sum()),
                "when_false_n": int((~cond).sum()),
                "when_false_rate": float(w[~cond].mean()) if (~cond).any() else None,
            }

        by_up_color = {}
        for c in range(6):
            m = (up == c) & (a != c)
            by_up_color[cube2.FACES[c]] = {
                "n": int(m.sum()),
                "error_rate": float(w[m].mean()) if m.any() else None,
                "pred_eq_Up_rate": float((pred3[m, s_idx] == c).mean()) if m.any() else None,
            }

        ubl_conditioned_p3[sname] = {
            "A_eq_B": split_rate(a == b),
            "A_eq_Up": split_rate(a == up),
            "A_eq_U": split_rate(a == u),
            "by_Up_color_when_Up_neq_A": by_up_color,
        }

    # 3. UBL joint 3-sticker error pattern & correlation, and UBL x UBR co-occurrence
    joint_patterns = {}
    for p in [2, 3, 7]:
        pred = lg[:, p].argmax(-1)
        w0 = pred[:, 0] != A_col[:, 0]
        w16 = pred[:, 16] != A_col[:, 16]
        w21 = pred[:, 21] != A_col[:, 21]
        combos = {}
        for b0 in (0, 1):
            for b1 in (0, 1):
                for b2 in (0, 1):
                    combos[f"U0={b0}_L0={b1}_B1={b2}"] = int(
                        ((w0 == b0) & (w16 == b1) & (w21 == b2)).sum()
                    )
        corr = np.corrcoef(np.vstack([w0.astype(float), w16.astype(float), w21.astype(float)]))
        ubl_w = w0 | w16 | w21
        ubr_w = (pred[:, [1, 5, 20]] != A_col[:, [1, 5, 20]]).any(1)
        joint_patterns[f"pass_{p+1}"] = {
            "ubl_3sticker_combos": combos,
            "ubl_binary_error_correlations": {
                "U0_L0": float(corr[0, 1]),
                "U0_B1": float(corr[0, 2]),
                "L0_B1": float(corr[1, 2]),
            },
            "ubl_ubr_cooccurrence": {
                "both_wrong": int((ubl_w & ubr_w).sum()),
                "UBL_only_wrong": int((ubl_w & ~ubr_w).sum()),
                "UBR_only_wrong": int((~ubl_w & ubr_w).sum()),
                "neither_wrong": int((~ubl_w & ~ubr_w).sum()),
            },
        }

    # 4. UBR mutually-distinct 4-color decomposition (A, B=U2, R2, const_U all distinct)
    ubr_distinct4 = {}
    for s_idx, sname in [(1, "U1"), (5, "R1"), (20, "B0")]:
        a = A_col[:, s_idx]
        b = B_col[:, s_idx]
        r2 = move_cols["R2"][:, s_idx]
        m = (a != 0) & (a != b) & (a != r2) & (b != 0) & (b != r2) & (r2 != 0)
        idx = np.flatnonzero(m)
        r = np.arange(len(idx))
        traj = []
        for p in range(8):
            pr = softmax_f64(lg[idx, p, s_idx])
            pA = pr[r, a[idx]]
            pCU = pr[r, 0]
            pR2 = pr[r, r2[idx]]
            pB = pr[r, b[idx]]
            pRem = 1.0 - pA - pCU - pR2 - pB
            traj.append(
                {
                    "pass": p + 1,
                    "P_A": float(pA.mean()),
                    "P_const_U": float(pCU.mean()),
                    "P_R2": float(pR2.mean()),
                    "P_B_U2": float(pB.mean()),
                    "P_remaining_2_colors_sum": float(pRem.mean()),
                }
            )
        ubr_distinct4[sname] = {"n_all4_distinct": int(len(idx)), "per_pass": traj}

    # 5. Confidence / entropy stratification: WRONG vs CORRECT on UBL and UBR across passes 2..8
    conf_strat = {}
    for gname, idxs in [("UBL", [0, 16, 21]), ("UBR", [1, 5, 20])]:
        rows_g = []
        for p in range(1, 8):
            sub = lg[:, p, idxs, :]
            pr = softmax_f64(sub)
            ent = -(pr * np.log(pr + 1e-30)).sum(-1)
            top1_p = pr.max(-1)
            pred = sub.argmax(-1)
            wrong = pred != A_col[:, idxs]
            s_sorted = np.sort(sub, axis=-1)
            gap = s_sorted[..., -1] - s_sorted[..., -2]
            pA = np.take_along_axis(pr, A_col[:, idxs, None], axis=-1)[..., 0]
            entry = {"pass": p + 1, "n_wrong_stickers": int(wrong.sum()), "n_correct_stickers": int((~wrong).sum())}
            if wrong.any():
                entry["wrong"] = {
                    "mean_P_top1": float(top1_p[wrong].mean()),
                    "median_P_top1": float(np.median(top1_p[wrong])),
                    "mean_P_A": float(pA[wrong].mean()),
                    "mean_entropy_nats": float(ent[wrong].mean()),
                    "median_entropy_nats": float(np.median(ent[wrong])),
                    "mean_top1_top2_gap": float(gap[wrong].mean()),
                }
            if (~wrong).any():
                entry["correct"] = {
                    "mean_P_A": float(pA[~wrong].mean()),
                    "mean_entropy_nats": float(ent[~wrong].mean()),
                    "median_entropy_nats": float(np.median(ent[~wrong])),
                    "mean_top1_top2_gap": float(gap[~wrong].mean()),
                }
            rows_g.append(entry)
        conf_strat[gname] = rows_g

    # 6. Pass 2 -> Pass 3 centered logit shift on U-layer stickers
    dl32 = lg[:, 2] - lg[:, 1]
    dl32_c = dl32 - dl32.mean(axis=-1, keepdims=True)
    rows_arr = np.arange(n)
    logit_shifts_p2_to_p3 = {}
    for s_idx in [0, 16, 21, 1, 5, 20, 2, 17, 8, 3, 4, 9]:
        sname = STICKER_NAMES[s_idx]
        a = A_col[:, s_idx]
        dA = float(dl32_c[rows_arr, s_idx, a].mean())
        entry = {"d_A": dA}
        for label, arr in [("B_U2", B_col), ("U", move_cols["U"]), ("Up", move_cols["U'"]), ("R2", move_cols["R2"])]:
            m = arr[:, s_idx] != a
            entry[f"d_{label}_when_neq_A"] = float(dl32_c[rows_arr[m], s_idx, arr[m, s_idx]].mean()) if m.any() else None
        other_vals = []
        for r in range(n):
            used = {int(A_col[r, s_idx]), int(B_col[r, s_idx]), int(move_cols["U"][r, s_idx]), int(move_cols["U'"][r, s_idx])}
            for c in range(6):
                if c not in used:
                    other_vals.append(float(dl32_c[r, s_idx, c]))
        entry["d_other_non_U_orbit"] = float(np.mean(other_vals))
        entry["by_constant_color"] = {cube2.FACES[c]: float(dl32_c[:, s_idx, c].mean()) for c in range(6)}
        logit_shifts_p2_to_p3[sname] = entry

    # 7. Pass 2 runner-up (top-2) on UBL and UBR when Pass 2 is correct
    pred2 = lg[:, 1].argmax(-1)
    top2_p2 = np.argsort(-lg[:, 1], axis=-1)[:, :, 1]
    p2_runner_up = {}
    for s_idx in [0, 16, 21, 1, 5, 20]:
        ok = pred2[:, s_idx] == A_col[:, s_idx]
        t2 = top2_p2[ok, s_idx]
        nn = int(ok.sum())
        p2_runner_up[STICKER_NAMES[s_idx]] = {
            "n_correct_p2": nn,
            "top2_eq_B_U2_rate": float((t2 == B_col[ok, s_idx]).mean()),
            "top2_eq_U_rate": float((t2 == move_cols["U"][ok, s_idx]).mean()),
            "top2_eq_Up_rate": float((t2 == move_cols["U'"][ok, s_idx]).mean()),
            "top2_color_histogram": {cube2.FACES[c]: int((t2 == c).sum()) for c in range(6)},
        }

    # 8. Distance head stratified by ok3 vs fail3
    ok3 = (lg[:, 2].argmax(-1) == A_col).all(1)
    dist_strat = {}
    for p in [1, 2, 3, 7]:
        pr = softmax_f64(dl[:, p])
        m1 = dl[:, p, 1] - np.delete(dl[:, p], 1, axis=1).max(axis=1)
        dist_strat[f"pass_{p+1}"] = {
            "stay_correct_p3_n": int(ok3.sum()),
            "stay_correct_p3_mean_margin_d1": float(m1[ok3].mean()),
            "stay_correct_p3_min_margin_d1": float(m1[ok3].min()),
            "stay_correct_p3_mean_P_d1": float(pr[ok3, 1].mean()),
            "fail_p3_n": int((~ok3).sum()),
            "fail_p3_mean_margin_d1": float(m1[~ok3].mean()),
            "fail_p3_min_margin_d1": float(m1[~ok3].min()),
            "fail_p3_mean_P_d1": float(pr[~ok3, 1].mean()),
        }

    return {
        "wrong_prediction_destinations": wrong_destinations,
        "ubl_conditioned_error_rates_pass3": ubl_conditioned_p3,
        "joint_error_patterns": joint_patterns,
        "ubr_distinct4_probability_decomposition": ubr_distinct4,
        "confidence_entropy_wrong_vs_correct": conf_strat,
        "pass2_to_pass3_centered_logit_shifts": logit_shifts_p2_to_p3,
        "pass2_runner_up_on_correct_stickers": p2_runner_up,
        "distance_head_stratified_by_pass3_outcome": dist_strat,
    }


def single_move_crosscheck(geom: dict[str, Any]) -> dict[str, Any]:
    """Read-only cross-check on existing cached n=128 x 9-generator logits."""
    buckets = {
        nm: int(md.bucket_of_keys(cube2.perm_keys(mv))[0])
        for nm, mv in zip(cube2.MOVE_NAMES, cube2.MOVES_ARR)
    }
    sm = np.load(EXPL_DIR / "single_move_dynamics_sample.npz")
    cnames = [c["name"] for c in geom["corners"]]
    out = {"generator_hash_buckets": buckets, "models": {}}

    for run in ["frontier8_xwide_anypath_seed1", "frontier8_xwide_anypath_seed0"]:
        slg = np.load(EXPL_DIR / f"{run}_single_move_logits.npz")["logits"]
        m_out = {}
        for mv_name in ["U2", "R2", "U", "U'"]:
            j = cube2.MOVE_NAMES.index(mv_name)
            ix = sm["move"] == j
            As = sm["A"][ix]
            Ac = cube2.perms_to_color_ids(As)
            m_out[mv_name] = {}
            for p in [2, 3, 7]:
                pred = slg[ix, p].argmax(-1)
                c_errs = {
                    cnames[si]: int((pred[:, cd.SLOTS[si]] != Ac[:, cd.SLOTS[si]]).any(1).sum())
                    for si in range(8)
                    if (pred[:, cd.SLOTS[si]] != Ac[:, cd.SLOTS[si]]).any()
                }
                m_out[mv_name][f"pass_{p+1}"] = {
                    "n": int(ix.sum()),
                    "exact_A": int((pred == Ac).all(1).sum()),
                    "wrong_corners": c_errs,
                }
        out["models"][run] = m_out
    return out


def main() -> None:
    table = cd.table_load()
    samp = np.load(EXPL_DIR / "confirm_D1_sample.npz")
    A, B, D = samp["A"], samp["B"], samp["D"]
    A_col = cube2.perms_to_color_ids(A)
    B_col = cube2.perms_to_color_ids(B)

    # Verify sample invariants
    u2_idx = cube2.MOVE_NAMES.index("U2")
    rel = cube2.relative(A, B)
    assert (D == 1).all(), "Not all D==1"
    assert (rel == cube2.MOVES_ARR[u2_idx]).all(), "Not all relative displacements are U2"

    move_cols = {
        nm: cube2.perms_to_color_ids(cube2.compose(A, np.broadcast_to(mv, A.shape)))
        for nm, mv in zip(cube2.MOVE_NAMES, cube2.MOVES_ARR)
    }

    swap_perm = cube2.IDENTITY.copy()
    for a_i, b_i in [(0, 1), (1, 0), (16, 20), (20, 16), (21, 5), (5, 21)]:
        swap_perm[a_i] = b_i
    swap_ubl_ubr_col = cube2.perms_to_color_ids(
        cube2.compose(A, np.broadcast_to(swap_perm, A.shape))
    )

    geom = build_geometry()
    per_sticker_ab_diff = {
        STICKER_NAMES[i]: float((A_col[:, i] != B_col[:, i]).mean()) for i in range(24)
    }

    models_out = {}
    for run in RUNS:
        print(f"Analyzing {run} ...", flush=True)
        models_out[run] = analyze_model(
            run, table, A, B, A_col, B_col, move_cols, swap_ubl_ubr_col, geom
        )

    print("Running deep seed1 diagnostics ...", flush=True)
    seed1_deep = deep_seed1_diagnostics(A, B, A_col, B_col, move_cols)

    print("Running single-move n=128 cross-check ...", flush=True)
    sm_check = single_move_crosscheck(geom)

    # Verify exact match with confirm_D1_results.json
    ref = json.loads((EXPL_DIR / "confirm_D1_results.json").read_text(encoding="utf-8"))
    reproduction_checks = {}
    for run in RUNS:
        ref_val = [r["valid"] for r in ref[run]]
        our_val = [r["raw_valid"] for r in models_out[run]["per_pass"]]
        ref_dh = [r["distance_head_correct"] for r in ref[run]]
        our_dh = [r["distance_head"]["correct_d1_count"] for r in models_out[run]["per_pass"]]
        assert ref_val == our_val, (run, ref_val, our_val)
        assert ref_dh == our_dh, (run, ref_dh, our_dh)
        reproduction_checks[run] = {
            "matches_confirm_D1_results_raw_valid": True,
            "matches_confirm_D1_results_distance_head": True,
        }

    payload = {
        "metadata": {
            "script": str(THIS_DIR / "antigravity_D1_logit_inspection.py"),
            "sample_file": str(EXPL_DIR / "confirm_D1_sample.npz"),
            "n_pairs": int(len(A)),
            "all_D_eq_1": True,
            "all_relative_displacement_eq_U2": True,
            "inference_or_training_run": False,
            "precision": "float64 CPU NumPy over cached float32 logits",
            "reproduction_checks": reproduction_checks,
        },
        "geometry": {
            "u2_moved_stickers": geom["u2_moved_stickers"],
            "u2_moved_sticker_names": geom["u2_moved_sticker_names"],
            "d_layer_free_stickers": geom["d_layer_free_stickers"],
            "dbl_fixed_stickers": geom["dbl_fixed_stickers"],
            "corners": geom["corners"],
            "sample_A_neq_B_fraction_by_sticker": per_sticker_ab_diff,
        },
        "models": models_out,
        "xwide_seed1_deep_diagnostics": seed1_deep,
        "independent_single_move_n128_crosscheck": sm_check,
    }

    out_json = THIS_DIR / "antigravity_D1_logit_inspection.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out_json} ({out_json.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
