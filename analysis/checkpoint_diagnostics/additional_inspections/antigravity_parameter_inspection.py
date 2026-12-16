"""Independent CPU-only static parameter inspection across the six midcube2x2 checkpoints.

Strict constraints:
- CPU ONLY (no GPU, no forward inference, no training, no probes).
- Loads one checkpoint at a time via torch.load(..., map_location="cpu",
  weights_only=False, mmap=True) and explicitly releases memory before the next.
- Never modifies checkpoints, repo files, or existing exploratory outputs.
- Produces descriptive static parameter statistics (norms, spectral norms,
  effective/stable ranks, pairwise cosine distances, outlier comparisons).
  Static parameter differences are descriptive and NOT causal evidence by themselves.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import platform
import time
from pathlib import Path
from typing import Any

# Force CPU-only before importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

# Match checkpoint_diagnostics.py paths and run order
WORKSPACE = Path(__file__).resolve().parents[3]
CKPT_DIR = Path(os.environ.get("MIDCUBE_CHECKPOINT_DIR", str(WORKSPACE / "checkpoints")))
RUNS = [
    "frontier8_anypath_seed0",
    "frontier8_wide_anypath_seed0",
    "frontier8_wide_anypath_seed1",
    "frontier8_wide_anypath_sched1024_seed0",
    "frontier8_xwide_anypath_seed0",
    "frontier8_xwide_anypath_seed1",
]
OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "antigravity_parameter_inspection.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_f64_np(t: torch.Tensor) -> np.ndarray:
    return t.detach().to(dtype=torch.float64, device="cpu").numpy()


def vector_stats(v: np.ndarray, ref_val: float | None = None) -> dict[str, Any]:
    """Descriptive statistics for a 1D parameter vector."""
    v = np.asarray(v, dtype=np.float64).ravel()
    n = int(v.size)
    l2 = float(np.linalg.norm(v))
    rms = l2 / math.sqrt(n) if n > 0 else 0.0
    mean = float(v.mean())
    std = float(v.std())
    centered = v - mean
    centered_l2 = float(np.linalg.norm(centered))
    centered_rms = centered_l2 / math.sqrt(n) if n > 0 else 0.0
    abs_v = np.abs(v)
    linf = float(abs_v.max())
    l1 = float(abs_v.sum())
    # Excess kurtosis (0 for Gaussian)
    if std > 1e-15:
        kurt = float(np.mean((centered / std) ** 4) - 3.0)
    else:
        kurt = 0.0
    out = {
        "numel": n,
        "l2": l2,
        "rms": rms,
        "mean": mean,
        "std": std,
        "centered_l2": centered_l2,
        "centered_rms": centered_rms,
        "l1": l1,
        "linf": linf,
        "max_over_rms": float(linf / rms) if rms > 1e-15 else 0.0,
        "min": float(v.min()),
        "p01": float(np.quantile(v, 0.01)),
        "p05": float(np.quantile(v, 0.05)),
        "median": float(np.median(v)),
        "p95": float(np.quantile(v, 0.95)),
        "p99": float(np.quantile(v, 0.99)),
        "max": float(v.max()),
        "frac_negative": float((v < 0.0).mean()),
        "excess_kurtosis": kurt,
    }
    if ref_val is not None:
        diff = v - ref_val
        diff_l2 = float(np.linalg.norm(diff))
        out["dist_from_ref_l2"] = diff_l2
        out["dist_from_ref_rms"] = diff_l2 / math.sqrt(n) if n > 0 else 0.0
        out["ref_val"] = float(ref_val)
    return out


def matrix_stats(W: np.ndarray, compute_svd: bool = True) -> dict[str, Any]:
    """Descriptive statistics for a 2D weight matrix W (m, n)."""
    W = np.asarray(W, dtype=np.float64)
    assert W.ndim == 2
    m, n = W.shape
    frob = float(np.linalg.norm(W, ord="fro"))
    rms = frob / math.sqrt(m * n)
    # Fan-in normalized Frobenius: ||W||_F / sqrt(m) (tracks RMS * sqrt(n), O(1) under 1/sqrt(n) init)
    row_norms = np.linalg.norm(W, axis=1)
    col_norms = np.linalg.norm(W, axis=0)
    abs_W = np.abs(W)
    linf = float(abs_W.max())
    out: dict[str, Any] = {
        "shape": [int(m), int(n)],
        "numel": int(m * n),
        "fro": frob,
        "rms": rms,
        "fro_over_sqrt_rows": frob / math.sqrt(m),
        "fro_over_sqrt_cols": frob / math.sqrt(n),
        "linf": linf,
        "max_over_rms": float(linf / rms) if rms > 1e-15 else 0.0,
        "mean": float(W.mean()),
        "std": float(W.std()),
        "row_norm_mean": float(row_norms.mean()),
        "row_norm_std": float(row_norms.std()),
        "row_norm_median": float(np.median(row_norms)),
        "row_norm_min": float(row_norms.min()),
        "row_norm_max": float(row_norms.max()),
        "row_norm_max_over_median": float(row_norms.max() / max(np.median(row_norms), 1e-15)),
        "col_norm_mean": float(col_norms.mean()),
        "col_norm_std": float(col_norms.std()),
        "col_norm_median": float(np.median(col_norms)),
        "col_norm_min": float(col_norms.min()),
        "col_norm_max": float(col_norms.max()),
        "col_norm_max_over_median": float(col_norms.max() / max(np.median(col_norms), 1e-15)),
    }
    if compute_svd:
        # Use torch.linalg.svdvals on CPU in float32 for speed, then cast to float64
        # (float32 SVD of 4096x1024 is fast and accurate to ~1e-6).
        # For smaller matrices (min(m,n) <= 512), float64 is also instantaneous.
        dtype = torch.float64 if max(m, n) <= 1024 else torch.float32
        s = torch.linalg.svdvals(torch.from_numpy(W).to(dtype=dtype)).to(torch.float64).numpy()
        s_sq = s ** 2
        s_sq_sum = float(s_sq.sum())
        s1 = float(s[0]) if s.size > 0 else 0.0
        s2 = float(s[1]) if s.size > 1 else 0.0
        smin = float(s[-1]) if s.size > 0 else 0.0
        stable_rank = float(s_sq_sum / (s1 * s1)) if s1 > 1e-15 else 0.0
        p = s_sq / max(s_sq_sum, 1e-30)
        p_nz = p[p > 0]
        eff_rank = float(math.exp(-float(np.sum(p_nz * np.log(p_nz))))) if p_nz.size > 0 else 0.0
        # Normalized effective rank as fraction of min(m, n)
        min_dim = min(m, n)
        out.update(
            {
                "spectral_norm": s1,
                "s2": s2,
                "s1_over_s2": float(s1 / max(s2, 1e-15)),
                "smin": smin,
                "cond_num": float(s1 / max(smin, 1e-15)),
                "stable_rank": stable_rank,
                "stable_rank_frac": stable_rank / min_dim,
                "effective_rank": eff_rank,
                "effective_rank_frac": eff_rank / min_dim,
                "top5_singular_values": [float(x) for x in s[:5]],
            }
        )
    return out


def pairwise_cosine(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Given X of shape (k, d), return (cos_sim, cos_dist = 1 - cos_sim) matrices."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = X / np.maximum(norms, 1e-15)
    sim = np.clip(Xn @ Xn.T, -1.0, 1.0)
    dist = 1.0 - sim
    np.fill_diagonal(dist, 0.0)
    return sim, dist


def leave_one_out_orth_residual(X: np.ndarray) -> list[dict[str, float]]:
    """For each row i of X (k, d), compute orthogonal residual off span{X[j] : j != i}."""
    k = X.shape[0]
    res = []
    for i in range(k):
        others = np.delete(X, i, axis=0)  # (k-1, d)
        # Orthonormal basis for row space of others via SVD
        _, s, Vt = np.linalg.svd(others, full_matrices=False)
        tol = 1e-10 * (s[0] if s.size else 1.0)
        basis = Vt[s > tol]  # (r, d)
        v = X[i]
        proj = (v @ basis.T) @ basis if basis.size else np.zeros_like(v)
        orth = v - proj
        v_norm = float(np.linalg.norm(v))
        orth_norm = float(np.linalg.norm(orth))
        proj_norm = float(np.linalg.norm(proj))
        res.append(
            {
                "pass": i + 1,
                "norm": v_norm,
                "proj_norm": proj_norm,
                "orth_norm": orth_norm,
                "orth_frac": orth_norm / max(v_norm, 1e-15),
            }
        )
    return res


def analyze_loop_embeddings(
    E: np.ndarray,
    sd_np: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Deep inspection of loop_emb.weight (n_loops, d_model)."""
    n_loops, d = E.shape
    E_feat_centered = E - E.mean(axis=1, keepdims=True)  # removes component invisible to LayerNorm
    E_pass_centered = E - E.mean(axis=0, keepdims=True)  # removes shared cross-pass mean vector

    raw_norms = np.linalg.norm(E, axis=1)
    feat_c_norms = np.linalg.norm(E_feat_centered, axis=1)
    pass_c_norms = np.linalg.norm(E_pass_centered, axis=1)

    mean_raw_norm = float(raw_norms.mean())
    std_raw_norm = float(raw_norms.std())
    mean_fc_norm = float(feat_c_norms.mean())
    std_fc_norm = float(feat_c_norms.std())

    sim_raw, dist_raw = pairwise_cosine(E)
    sim_fc, dist_fc = pairwise_cosine(E_feat_centered)
    sim_pc, dist_pc = pairwise_cosine(E_pass_centered)

    # Pairwise Euclidean distances
    diff_sq = np.sum((E[:, None, :] - E[None, :, :]) ** 2, axis=-1)
    euclid = np.sqrt(np.maximum(diff_sq, 0.0))

    # Leave-one-out orthogonal residuals (both raw and feature-centered)
    loo_raw = leave_one_out_orth_residual(E)
    loo_fc = leave_one_out_orth_residual(E_feat_centered)

    # SVD of E and pass-centered E
    s_raw = np.linalg.svd(E, compute_uv=False)
    s_pc = np.linalg.svd(E_pass_centered, compute_uv=False)
    p_raw = (s_raw ** 2) / max(float(np.sum(s_raw ** 2)), 1e-30)
    eff_rank_raw = float(math.exp(-float(np.sum(p_raw[p_raw > 0] * np.log(p_raw[p_raw > 0])))))
    p_pc = (s_pc ** 2) / max(float(np.sum(s_pc ** 2)), 1e-30)
    eff_rank_pc = float(math.exp(-float(np.sum(p_pc[p_pc > 0] * np.log(p_pc[p_pc > 0])))))

    # Alignment with key static matrices/vectors in the network
    head_W = sd_np["head.weight"]           # (6, d)
    dist_W = sd_np["dist_head.weight"]      # (12, d)
    final_ln_w = sd_np["norm.weight"]       # (d,)
    l0_ln1_w = sd_np["enc.layers.0.norm1.weight"]  # (d,)
    l0_ln1_b = sd_np["enc.layers.0.norm1.bias"]    # (d,)
    l0_in = sd_np["enc.layers.0.self_attn.in_proj_weight"]  # (3d, d)
    l0_Wq, l0_Wk, l0_Wv = l0_in[:d], l0_in[d : 2 * d], l0_in[2 * d :]
    l0_W1 = sd_np["enc.layers.0.linear1.weight"]            # (d_ff, d)

    # Compute subspace/operator responses to unit-normalized feature-centered e_t (after LN scale gamma_1)
    def _cos_1d(a: np.ndarray, b: np.ndarray) -> float:
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        return float(np.dot(a, b) / max(na * nb, 1e-15))

    head_W_fro = float(np.linalg.norm(head_W, "fro"))
    dist_W_fro = float(np.linalg.norm(dist_W, "fro"))
    l0_Wq_fro = float(np.linalg.norm(l0_Wq, "fro"))
    l0_Wk_fro = float(np.linalg.norm(l0_Wk, "fro"))
    l0_Wv_fro = float(np.linalg.norm(l0_Wv, "fro"))
    l0_W1_fro = float(np.linalg.norm(l0_W1, "fro"))

    per_pass = []
    for t in range(n_loops):
        e = E[t]
        ec = E_feat_centered[t]
        u = e / max(float(raw_norms[t]), 1e-15)
        uc = ec / max(float(feat_c_norms[t]), 1e-15)
        # LN-scaled unit direction entering layer 0 attention
        u_ln = uc * l0_ln1_w
        others_idx = [j for j in range(n_loops) if j != t]
        late_idx = [j for j in range(3, n_loops) if j != t]  # passes 4..8 excluding self
        vs = vector_stats(e)
        per_pass.append(
            {
                "pass": t + 1,
                "index_t": t,
                "l2": float(raw_norms[t]),
                "rms": float(raw_norms[t] / math.sqrt(d)),
                "feat_centered_l2": float(feat_c_norms[t]),
                "feat_centered_rms": float(feat_c_norms[t] / math.sqrt(d)),
                "dc_mean": float(e.mean()),
                "dc_energy_frac": float(1.0 - (feat_c_norms[t] ** 2) / max(raw_norms[t] ** 2, 1e-30)),
                "pass_centered_l2": float(pass_c_norms[t]),
                "rel_l2_to_mean": float(raw_norms[t] / max(mean_raw_norm, 1e-15)),
                "z_l2_within_ckpt": float((raw_norms[t] - mean_raw_norm) / max(std_raw_norm, 1e-15)),
                "rel_fc_l2_to_mean": float(feat_c_norms[t] / max(mean_fc_norm, 1e-15)),
                "z_fc_l2_within_ckpt": float((feat_c_norms[t] - mean_fc_norm) / max(std_fc_norm, 1e-15)),
                "linf": vs["linf"],
                "max_over_rms": vs["max_over_rms"],
                "excess_kurtosis": vs["excess_kurtosis"],
                "mean_cos_dist_to_others_raw": float(dist_raw[t, others_idx].mean()),
                "min_cos_dist_to_others_raw": float(dist_raw[t, others_idx].min()),
                "nearest_other_pass_raw": int(others_idx[int(np.argmin(dist_raw[t, others_idx]))] + 1),
                "mean_cos_dist_to_others_fc": float(dist_fc[t, others_idx].mean()),
                "mean_cos_dist_to_passes_4_to_8_raw": float(dist_raw[t, late_idx].mean()) if late_idx else 0.0,
                "mean_euclid_to_others": float(euclid[t, others_idx].mean()),
                "loo_orth_frac_raw": loo_raw[t]["orth_frac"],
                "loo_orth_frac_fc": loo_fc[t]["orth_frac"],
                # Descriptive alignment with downstream / layer-0 linear maps (unit-normalized)
                "cos_with_l0_norm1_weight": _cos_1d(u, l0_ln1_w),
                "cos_with_l0_norm1_bias": _cos_1d(u, l0_ln1_b),
                "cos_with_final_norm_weight": _cos_1d(u, final_ln_w),
                "head_proj_norm_raw_e": float(np.linalg.norm(head_W @ (e * final_ln_w))),
                "head_proj_rel_unit": float(np.linalg.norm(head_W @ uc) / max(head_W_fro / math.sqrt(d), 1e-15)),
                "dist_head_proj_rel_unit": float(np.linalg.norm(dist_W @ uc) / max(dist_W_fro / math.sqrt(d), 1e-15)),
                "l0_Wq_gain_unit_ln": float(np.linalg.norm(l0_Wq @ u_ln) / max(l0_Wq_fro / math.sqrt(d), 1e-15)),
                "l0_Wk_gain_unit_ln": float(np.linalg.norm(l0_Wk @ u_ln) / max(l0_Wk_fro / math.sqrt(d), 1e-15)),
                "l0_Wv_gain_unit_ln": float(np.linalg.norm(l0_Wv @ u_ln) / max(l0_Wv_fro / math.sqrt(d), 1e-15)),
                "l0_W1_gain_unit": float(np.linalg.norm(l0_W1 @ uc) / max(l0_W1_fro / math.sqrt(d), 1e-15)),
            }
        )

    consecutive = []
    for t in range(1, n_loops):
        delta = E[t] - E[t - 1]
        consecutive.append(
            {
                "from_pass": t,
                "to_pass": t + 1,
                "cos_sim_raw": float(sim_raw[t - 1, t]),
                "cos_dist_raw": float(dist_raw[t - 1, t]),
                "cos_sim_fc": float(sim_fc[t - 1, t]),
                "cos_dist_fc": float(dist_fc[t - 1, t]),
                "euclid_diff": float(np.linalg.norm(delta)),
                "rms_diff": float(np.linalg.norm(delta) / math.sqrt(d)),
                "norm_ratio_to_over_from": float(raw_norms[t] / max(raw_norms[t - 1], 1e-15)),
            }
        )

    # Cumulative sum norms (since loop_emb is added onto residual stream each pass)
    cumsum_E = np.cumsum(E, axis=0)
    cumsum_norms = [float(np.linalg.norm(cumsum_E[t])) for t in range(n_loops)]

    # Overall off-diagonal cosine distance stats
    triu = np.triu_indices(n_loops, k=1)
    off_raw = dist_raw[triu]
    off_fc = dist_fc[triu]

    return {
        "shape": [int(n_loops), int(d)],
        "matrix_stats": matrix_stats(E, compute_svd=True),
        "singular_values_raw": [float(x) for x in s_raw],
        "singular_values_pass_centered": [float(x) for x in s_pc],
        "effective_rank_raw": eff_rank_raw,
        "effective_rank_pass_centered": eff_rank_pc,
        "mean_l2": mean_raw_norm,
        "std_l2": std_raw_norm,
        "cv_l2": float(std_raw_norm / max(mean_raw_norm, 1e-15)),
        "mean_rms": mean_raw_norm / math.sqrt(d),
        "mean_feat_centered_l2": mean_fc_norm,
        "mean_feat_centered_rms": mean_fc_norm / math.sqrt(d),
        "offdiag_cos_dist_raw_mean": float(off_raw.mean()),
        "offdiag_cos_dist_raw_std": float(off_raw.std()),
        "offdiag_cos_dist_raw_min": float(off_raw.min()),
        "offdiag_cos_dist_raw_max": float(off_raw.max()),
        "offdiag_cos_dist_fc_mean": float(off_fc.mean()),
        "per_pass": per_pass,
        "consecutive_transitions": consecutive,
        "cumsum_l2": cumsum_norms,
        "pairwise_cos_sim_raw": [[float(x) for x in row] for row in sim_raw],
        "pairwise_cos_dist_raw": [[float(x) for x in row] for row in dist_raw],
        "pairwise_cos_dist_fc": [[float(x) for x in row] for row in dist_fc],
        "pairwise_cos_dist_pass_centered": [[float(x) for x in row] for row in dist_pc],
        "pairwise_euclid_dist": [[float(x) for x in row] for row in euclid],
    }


def analyze_encoder_layer(
    layer_idx: int,
    sd_np: dict[str, np.ndarray],
    d_model: int,
    n_heads: int,
) -> dict[str, Any]:
    """Inspect LayerNorm, Attention (Q/K/V/O + per-head + composite circuits), and FFN for one layer."""
    p = f"enc.layers.{layer_idx}."
    norm1_w = sd_np[p + "norm1.weight"]
    norm1_b = sd_np[p + "norm1.bias"]
    norm2_w = sd_np[p + "norm2.weight"]
    norm2_b = sd_np[p + "norm2.bias"]

    in_w = sd_np[p + "self_attn.in_proj_weight"]  # (3d, d)
    in_b = sd_np[p + "self_attn.in_proj_bias"]    # (3d,)
    out_w = sd_np[p + "self_attn.out_proj.weight"]  # (d, d)
    out_b = sd_np[p + "self_attn.out_proj.bias"]    # (d,)

    lin1_w = sd_np[p + "linear1.weight"]  # (d_ff, d)
    lin1_b = sd_np[p + "linear1.bias"]    # (d_ff,)
    lin2_w = sd_np[p + "linear2.weight"]  # (d, d_ff)
    lin2_b = sd_np[p + "linear2.bias"]    # (d,)

    Wq, Wk, Wv = in_w[:d_model], in_w[d_model : 2 * d_model], in_w[2 * d_model :]
    bq, bk, bv = in_b[:d_model], in_b[d_model : 2 * d_model], in_b[2 * d_model :]

    # Individual matrix statistics
    st_Wq = matrix_stats(Wq)
    st_Wk = matrix_stats(Wk)
    st_Wv = matrix_stats(Wv)
    st_Wo = matrix_stats(out_w)
    st_in = matrix_stats(in_w)
    st_W1 = matrix_stats(lin1_w)
    st_W2 = matrix_stats(lin2_w)

    # Composite circuits (Pre-LN scaled)
    # Attention OV circuit: W_O @ W_V @ diag(norm1_w)
    Wv_ln = Wv * norm1_w[None, :]
    W_ov = out_w @ Wv
    W_ov_ln = out_w @ Wv_ln
    st_W_ov = matrix_stats(W_ov)
    st_W_ov_ln = matrix_stats(W_ov_ln)

    # Pre-LN scaled FFN input matrix W1 @ diag(norm2_w)
    W1_ln = lin1_w * norm2_w[None, :]
    st_W1_ln = matrix_stats(W1_ln)
    # Upper-bound linear gain proxies (note GELU max derivative ~ 1.129, typical ~ 0.5-1.0)
    attn_gain_product_spec = st_Wo["spectral_norm"] * matrix_stats(Wv_ln)["spectral_norm"]
    ffn_gain_product_spec = st_W2["spectral_norm"] * st_W1_ln["spectral_norm"]

    # Per-head breakdown
    d_head = d_model // n_heads
    heads = []
    for h in range(n_heads):
        sl = slice(h * d_head, (h + 1) * d_head)
        Wqh = Wq[sl, :]            # (d_head, d_model)
        Wkh = Wk[sl, :]            # (d_head, d_model)
        Wvh = Wv[sl, :]            # (d_head, d_model)
        Woh = out_w[:, sl]         # (d_model, d_head)
        # Bilinear QK logit matrix (1/sqrt(d_head)) W_Qh^T W_Kh (with LN1 scale on both sides)
        Wqh_ln = Wqh * norm1_w[None, :]
        Wkh_ln = Wkh * norm1_w[None, :]
        # SVD of small (d_head, d_model) matrices is very fast
        sq = float(np.linalg.svd(Wqh, compute_uv=False)[0])
        sk = float(np.linalg.svd(Wkh, compute_uv=False)[0])
        sv = float(np.linalg.svd(Wvh, compute_uv=False)[0])
        so = float(np.linalg.svd(Woh, compute_uv=False)[0])
        # OV circuit for head h: Woh @ Wvh (d_model, d_model) has rank <= d_head;
        # singular values equal singular values of R_o @ R_v where QR gives (d_head, d_head)!
        _, Ro = np.linalg.qr(Woh, mode="reduced")
        _, Rv = np.linalg.qr(Wvh.T, mode="reduced")
        s_ov_h = np.linalg.svd(Ro @ Rv.T, compute_uv=False)
        # QK circuit for head h (LN-scaled): (1/sqrt(d_head)) Wqh_ln^T @ Wkh_ln
        _, Rq = np.linalg.qr(Wqh_ln.T, mode="reduced")
        _, Rk = np.linalg.qr(Wkh_ln.T, mode="reduced")
        s_qk_h = np.linalg.svd((Rq @ Rk.T) / math.sqrt(d_head), compute_uv=False)
        heads.append(
            {
                "head": h,
                "Wq_fro": float(np.linalg.norm(Wqh, "fro")),
                "Wk_fro": float(np.linalg.norm(Wkh, "fro")),
                "Wv_fro": float(np.linalg.norm(Wvh, "fro")),
                "Wo_fro": float(np.linalg.norm(Woh, "fro")),
                "Wq_spec": sq,
                "Wk_spec": sk,
                "Wv_spec": sv,
                "Wo_spec": so,
                "OV_fro": float(np.linalg.norm(s_ov_h)),
                "OV_spec": float(s_ov_h[0]),
                "QK_ln_fro": float(np.linalg.norm(s_qk_h)),
                "QK_ln_spec": float(s_qk_h[0]),
            }
        )

    # Aggregate branch norms & ratios
    attn_weight_sq = st_in["fro"] ** 2 + st_Wo["fro"] ** 2
    attn_weight_numel = st_in["numel"] + st_Wo["numel"]
    attn_weight_fro = math.sqrt(attn_weight_sq)
    attn_weight_rms = attn_weight_fro / math.sqrt(attn_weight_numel)

    attn_bias_sq = float(np.sum(in_b ** 2) + np.sum(out_b ** 2))
    attn_bias_fro = math.sqrt(attn_bias_sq)

    ffn_weight_sq = st_W1["fro"] ** 2 + st_W2["fro"] ** 2
    ffn_weight_numel = st_W1["numel"] + st_W2["numel"]
    ffn_weight_fro = math.sqrt(ffn_weight_sq)
    ffn_weight_rms = ffn_weight_fro / math.sqrt(ffn_weight_numel)

    ffn_bias_sq = float(np.sum(lin1_b ** 2) + np.sum(lin2_b ** 2))
    ffn_bias_fro = math.sqrt(ffn_bias_sq)

    # MLP neuron-level norms (coupled row i of W1 and col i of W2)
    w1_row_norms = np.linalg.norm(lin1_w, axis=1)
    w2_col_norms = np.linalg.norm(lin2_w, axis=0)
    neuron_prod = w1_row_norms * w2_col_norms

    return {
        "layer": layer_idx,
        "norm1": {
            "weight": vector_stats(norm1_w, ref_val=1.0),
            "bias": vector_stats(norm1_b, ref_val=0.0),
        },
        "norm2": {
            "weight": vector_stats(norm2_w, ref_val=1.0),
            "bias": vector_stats(norm2_b, ref_val=0.0),
        },
        "attention": {
            "in_proj_weight": st_in,
            "Wq": st_Wq,
            "Wk": st_Wk,
            "Wv": st_Wv,
            "Wo": st_Wo,
            "bq": vector_stats(bq, ref_val=0.0),
            "bk": vector_stats(bk, ref_val=0.0),
            "bv": vector_stats(bv, ref_val=0.0),
            "bo": vector_stats(out_b, ref_val=0.0),
            "OV_circuit": st_W_ov,
            "OV_circuit_ln1_scaled": st_W_ov_ln,
            "gain_product_spec_Wo_Wv_ln1": attn_gain_product_spec,
            "total_weight_fro": attn_weight_fro,
            "total_weight_rms": attn_weight_rms,
            "total_weight_numel": attn_weight_numel,
            "total_bias_l2": attn_bias_fro,
            "per_head": heads,
            "head_OV_spec_max_over_median": float(
                max(h["OV_spec"] for h in heads)
                / max(float(np.median([h["OV_spec"] for h in heads])), 1e-15)
            ),
            "head_QK_ln_spec_max_over_median": float(
                max(h["QK_ln_spec"] for h in heads)
                / max(float(np.median([h["QK_ln_spec"] for h in heads])), 1e-15)
            ),
        },
        "ffn": {
            "linear1_weight": st_W1,
            "linear1_weight_ln2_scaled": st_W1_ln,
            "linear1_bias": vector_stats(lin1_b, ref_val=0.0),
            "linear2_weight": st_W2,
            "linear2_bias": vector_stats(lin2_b, ref_val=0.0),
            "gain_product_spec_W2_W1_ln2": ffn_gain_product_spec,
            "total_weight_fro": ffn_weight_fro,
            "total_weight_rms": ffn_weight_rms,
            "total_weight_numel": ffn_weight_numel,
            "total_bias_l2": ffn_bias_fro,
            "neuron_prod_mean": float(neuron_prod.mean()),
            "neuron_prod_median": float(np.median(neuron_prod)),
            "neuron_prod_p99": float(np.quantile(neuron_prod, 0.99)),
            "neuron_prod_max": float(neuron_prod.max()),
            "neuron_prod_max_over_median": float(
                neuron_prod.max() / max(float(np.median(neuron_prod)), 1e-15)
            ),
        },
        "branch_ratios": {
            "attn_over_ffn_weight_fro": float(attn_weight_fro / max(ffn_weight_fro, 1e-15)),
            "attn_over_ffn_weight_rms": float(attn_weight_rms / max(ffn_weight_rms, 1e-15)),
            "Wo_over_W2_spectral": float(st_Wo["spectral_norm"] / max(st_W2["spectral_norm"], 1e-15)),
            "Wo_over_W2_rms": float(st_Wo["rms"] / max(st_W2["rms"], 1e-15)),
            "OV_ln1_spec_over_ffn_gain_spec": float(
                st_W_ov_ln["spectral_norm"] / max(ffn_gain_product_spec, 1e-15)
            ),
            "attn_gain_prod_over_ffn_gain_prod": float(
                attn_gain_product_spec / max(ffn_gain_product_spec, 1e-15)
            ),
            "norm1_over_norm2_rms": float(
                vector_stats(norm1_w)["rms"] / max(vector_stats(norm2_w)["rms"], 1e-15)
            ),
        },
    }


def inspect_single_checkpoint(run: str) -> dict[str, Any]:
    """Load ONE checkpoint with mmap=True on CPU, inspect all weights, and free memory."""
    t0 = time.time()
    path = CKPT_DIR / f"{run}_best.pt"
    if not path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {path}")

    file_size = path.stat().st_size
    sha = sha256_file(path)

    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    try:
        model_cfg = dict(ck["model_cfg"])
        train_cfg = dict(ck.get("train_cfg", {}))
        step = int(ck["step"])
        train_state = ck.get("train_state", {})
        sd = ck["model"]
        sd_keys = list(sd.keys())

        # Extract numpy float64 views of model weights only (never touch ck["opt"])
        sd_np = {k: _to_f64_np(v) for k, v in sd.items()}
    finally:
        # Release mmap'd checkpoint object (including optimizer references) immediately
        del ck
        gc.collect()

    d_model = int(model_cfg["d_model"])
    n_layers = int(model_cfg["n_layers"])
    n_heads = int(model_cfg["n_heads"])
    n_loops = int(model_cfg["n_loops"])

    # Global model parameter norms
    total_params = sum(int(v.size) for v in sd_np.values())
    total_sq = sum(float(np.sum(v ** 2)) for v in sd_np.values())
    total_fro = math.sqrt(total_sq)

    # Loop embeddings
    loop_res = analyze_loop_embeddings(sd_np["loop_emb.weight"], sd_np)

    # Static embeddings & heads
    tok_st = matrix_stats(sd_np["tok.weight"])
    facelet_st = matrix_stats(sd_np["facelet.weight"])
    segment_st = matrix_stats(sd_np["segment.weight"])
    # Rough expected RMS of initial h_0 = tok + facelet + segment (assuming approx orthogonality)
    init_rms_quad = math.sqrt(tok_st["rms"] ** 2 + facelet_st["rms"] ** 2 + segment_st["rms"] ** 2)

    final_norm = {
        "weight": vector_stats(sd_np["norm.weight"], ref_val=1.0),
        "bias": vector_stats(sd_np["norm.bias"], ref_val=0.0),
    }
    head_res = {
        "weight": matrix_stats(sd_np["head.weight"]),
        "bias": vector_stats(sd_np["head.bias"], ref_val=0.0),
    }
    dist_head_res = {
        "weight": matrix_stats(sd_np["dist_head.weight"]),
        "bias": vector_stats(sd_np["dist_head.bias"], ref_val=0.0),
    }

    # Encoder layers
    layers = [
        analyze_encoder_layer(l_idx, sd_np, d_model=d_model, n_heads=n_heads)
        for l_idx in range(n_layers)
    ]

    # Cross-layer ratios (for n_layers == 2)
    cross_layer = {}
    if n_layers >= 2:
        l0, l1 = layers[0], layers[1]
        cross_layer = {
            "l1_over_l0_attn_fro": l1["attention"]["total_weight_fro"] / max(l0["attention"]["total_weight_fro"], 1e-15),
            "l1_over_l0_ffn_fro": l1["ffn"]["total_weight_fro"] / max(l0["ffn"]["total_weight_fro"], 1e-15),
            "l1_over_l0_OV_ln1_spec": l1["attention"]["OV_circuit_ln1_scaled"]["spectral_norm"]
            / max(l0["attention"]["OV_circuit_ln1_scaled"]["spectral_norm"], 1e-15),
            "l1_over_l0_ffn_gain_spec": l1["ffn"]["gain_product_spec_W2_W1_ln2"]
            / max(l0["ffn"]["gain_product_spec_W2_W1_ln2"], 1e-15),
            "l1_over_l0_norm1_rms": l1["norm1"]["weight"]["rms"] / max(l0["norm1"]["weight"]["rms"], 1e-15),
            "l1_over_l0_norm2_rms": l1["norm2"]["weight"]["rms"] / max(l0["norm2"]["weight"]["rms"], 1e-15),
        }

    # Ratio of loop_emb RMS to initial input embedding RMS
    loop_to_init_rms_ratio = loop_res["mean_rms"] / max(init_rms_quad, 1e-15)
    pass3_to_init_rms_ratio = loop_res["per_pass"][2]["rms"] / max(init_rms_quad, 1e-15) if n_loops >= 3 else 0.0

    # Release numpy copies before returning
    del sd_np
    gc.collect()

    elapsed = time.time() - t0
    return {
        "run": run,
        "checkpoint_path": str(path),
        "file_size_bytes": file_size,
        "checkpoint_sha256": sha,
        "step": step,
        "model_cfg": model_cfg,
        "train_cfg_summary": {
            k: train_cfg.get(k)
            for k in (
                "steps",
                "batch_size",
                "lr",
                "weight_decay",
                "warmup",
                "seed",
                "curriculum",
                "fixed_unlocks",
                "path_samples",
                "out_init",
                "dist_loss_weight",
            )
            if k in train_cfg
        },
        "train_state_summary": {
            "cur_max": train_state.get("cur_max"),
            "best": train_state.get("best"),
            "n_unlocks": len(train_state.get("unlocks", [])),
            "unlocks": train_state.get("unlocks", []),
        },
        "n_state_dict_keys": len(sd_keys),
        "total_params": total_params,
        "total_weight_fro": total_fro,
        "total_weight_rms": total_fro / math.sqrt(total_params),
        "static_embeddings": {
            "tok": tok_st,
            "facelet": facelet_st,
            "segment": segment_st,
            "init_quad_rms": init_rms_quad,
            "loop_mean_over_init_quad_rms": loop_to_init_rms_ratio,
            "pass3_over_init_quad_rms": pass3_to_init_rms_ratio,
        },
        "loop_emb": loop_res,
        "final_norm": final_norm,
        "head": head_res,
        "dist_head": dist_head_res,
        "encoder_layers": layers,
        "cross_layer_ratios": cross_layer,
        "inspection_seconds": round(elapsed, 3),
    }


def compute_cross_checkpoint_comparisons(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compare key width-normalized and relative metrics across all 6 checkpoints,
    highlighting frontier8_xwide_anypath_seed1 vs xwide_seed0 and vs all 5 others."""
    runs = list(results.keys())
    s1 = "frontier8_xwide_anypath_seed1"
    s0 = "frontier8_xwide_anypath_seed0"

    def extract_metrics(r: dict[str, Any]) -> dict[str, float]:
        le = r["loop_emb"]
        p1, p2, p3, p4 = le["per_pass"][0], le["per_pass"][1], le["per_pass"][2], le["per_pass"][3]
        l0, l1 = r["encoder_layers"][0], r["encoder_layers"][1]
        return {
            # Pass-3 embedding metrics (scale-free / width-normalized)
            "loop_emb_mean_rms": le["mean_rms"],
            "loop_emb_cv_l2": le["cv_l2"],
            "loop_emb_eff_rank_raw": le["effective_rank_raw"],
            "loop_emb_eff_rank_pass_centered": le["effective_rank_pass_centered"],
            "loop_emb_offdiag_cos_dist_mean": le["offdiag_cos_dist_raw_mean"],
            "pass3_rms": p3["rms"],
            "pass3_fc_rms": p3["feat_centered_rms"],
            "pass3_rel_l2_to_mean": p3["rel_l2_to_mean"],
            "pass3_z_l2_within_ckpt": p3["z_l2_within_ckpt"],
            "pass3_rel_fc_l2_to_mean": p3["rel_fc_l2_to_mean"],
            "pass3_dc_energy_frac": p3["dc_energy_frac"],
            "pass3_max_over_rms": p3["max_over_rms"],
            "pass3_excess_kurtosis": p3["excess_kurtosis"],
            "pass3_mean_cos_dist_to_others": p3["mean_cos_dist_to_others_raw"],
            "pass3_mean_cos_dist_to_passes_4_8": p3["mean_cos_dist_to_passes_4_to_8_raw"],
            "pass3_loo_orth_frac_raw": p3["loo_orth_frac_raw"],
            "pass3_loo_orth_frac_fc": p3["loo_orth_frac_fc"],
            "pass2_to_pass3_cos_dist_raw": le["consecutive_transitions"][1]["cos_dist_raw"],
            "pass2_to_pass3_rms_diff": le["consecutive_transitions"][1]["rms_diff"],
            "pass2_to_pass3_norm_ratio": le["consecutive_transitions"][1]["norm_ratio_to_over_from"],
            "pass3_to_pass4_cos_dist_raw": le["consecutive_transitions"][2]["cos_dist_raw"],
            "pass1_to_pass2_cos_dist_raw": le["consecutive_transitions"][0]["cos_dist_raw"],
            "pass3_over_init_quad_rms": r["static_embeddings"]["pass3_over_init_quad_rms"],
            "pass3_head_proj_rel_unit": p3["head_proj_rel_unit"],
            "pass3_dist_head_proj_rel_unit": p3["dist_head_proj_rel_unit"],
            "pass3_l0_Wv_gain_unit_ln": p3["l0_Wv_gain_unit_ln"],
            "pass3_l0_W1_gain_unit": p3["l0_W1_gain_unit"],
            # Pass 2 & Pass 4 context
            "pass2_rel_l2_to_mean": p2["rel_l2_to_mean"],
            "pass4_rel_l2_to_mean": p4["rel_l2_to_mean"],
            "pass1_rel_l2_to_mean": p1["rel_l2_to_mean"],
            # LayerNorms (RMS and distance from 1 / 0)
            "l0_norm1_w_rms": l0["norm1"]["weight"]["rms"],
            "l0_norm1_w_max": l0["norm1"]["weight"]["max"],
            "l0_norm1_b_rms": l0["norm1"]["bias"]["rms"],
            "l0_norm2_w_rms": l0["norm2"]["weight"]["rms"],
            "l0_norm2_w_max": l0["norm2"]["weight"]["max"],
            "l0_norm2_b_rms": l0["norm2"]["bias"]["rms"],
            "l1_norm1_w_rms": l1["norm1"]["weight"]["rms"],
            "l1_norm1_w_max": l1["norm1"]["weight"]["max"],
            "l1_norm1_b_rms": l1["norm1"]["bias"]["rms"],
            "l1_norm2_w_rms": l1["norm2"]["weight"]["rms"],
            "l1_norm2_w_max": l1["norm2"]["weight"]["max"],
            "l1_norm2_b_rms": l1["norm2"]["bias"]["rms"],
            "final_norm_w_rms": r["final_norm"]["weight"]["rms"],
            "final_norm_b_rms": r["final_norm"]["bias"]["rms"],
            # Attention & FFN spectral norms and branch ratios (width-comparable)
            "l0_attn_OV_ln1_spec": l0["attention"]["OV_circuit_ln1_scaled"]["spectral_norm"],
            "l0_attn_Wo_spec": l0["attention"]["Wo"]["spectral_norm"],
            "l0_attn_Wv_spec": l0["attention"]["Wv"]["spectral_norm"],
            "l0_attn_Wq_spec": l0["attention"]["Wq"]["spectral_norm"],
            "l0_attn_Wk_spec": l0["attention"]["Wk"]["spectral_norm"],
            "l0_ffn_W1_spec": l0["ffn"]["linear1_weight"]["spectral_norm"],
            "l0_ffn_W2_spec": l0["ffn"]["linear2_weight"]["spectral_norm"],
            "l0_ffn_gain_spec": l0["ffn"]["gain_product_spec_W2_W1_ln2"],
            "l0_attn_over_ffn_rms": l0["branch_ratios"]["attn_over_ffn_weight_rms"],
            "l0_Wo_over_W2_spec": l0["branch_ratios"]["Wo_over_W2_spectral"],
            "l0_OV_over_ffn_gain_spec": l0["branch_ratios"]["OV_ln1_spec_over_ffn_gain_spec"],
            "l0_head_OV_max_over_med": l0["attention"]["head_OV_spec_max_over_median"],
            "l0_head_QK_max_over_med": l0["attention"]["head_QK_ln_spec_max_over_median"],
            "l0_ffn_neuron_max_over_med": l0["ffn"]["neuron_prod_max_over_median"],
            "l1_attn_OV_ln1_spec": l1["attention"]["OV_circuit_ln1_scaled"]["spectral_norm"],
            "l1_attn_Wo_spec": l1["attention"]["Wo"]["spectral_norm"],
            "l1_attn_Wv_spec": l1["attention"]["Wv"]["spectral_norm"],
            "l1_attn_Wq_spec": l1["attention"]["Wq"]["spectral_norm"],
            "l1_attn_Wk_spec": l1["attention"]["Wk"]["spectral_norm"],
            "l1_ffn_W1_spec": l1["ffn"]["linear1_weight"]["spectral_norm"],
            "l1_ffn_W2_spec": l1["ffn"]["linear2_weight"]["spectral_norm"],
            "l1_ffn_gain_spec": l1["ffn"]["gain_product_spec_W2_W1_ln2"],
            "l1_attn_over_ffn_rms": l1["branch_ratios"]["attn_over_ffn_weight_rms"],
            "l1_Wo_over_W2_spec": l1["branch_ratios"]["Wo_over_W2_spectral"],
            "l1_OV_over_ffn_gain_spec": l1["branch_ratios"]["OV_ln1_spec_over_ffn_gain_spec"],
            "l1_head_OV_max_over_med": l1["attention"]["head_OV_spec_max_over_median"],
            "l1_head_QK_max_over_med": l1["attention"]["head_QK_ln_spec_max_over_median"],
            "l1_ffn_neuron_max_over_med": l1["ffn"]["neuron_prod_max_over_median"],
            "head_spec": r["head"]["weight"]["spectral_norm"],
            "dist_head_spec": r["dist_head"]["weight"]["spectral_norm"],
            "l1_over_l0_attn_fro": r["cross_layer_ratios"]["l1_over_l0_attn_fro"],
            "l1_over_l0_ffn_fro": r["cross_layer_ratios"]["l1_over_l0_ffn_fro"],
        }

    per_run_table = {run: extract_metrics(results[run]) for run in runs}
    metric_names = list(per_run_table[runs[0]].keys())

    summary = {}
    for m in metric_names:
        vals = {run: per_run_table[run][m] for run in runs}
        arr_all = np.array([vals[r] for r in runs], dtype=np.float64)
        others = [vals[r] for r in runs if r != s1]
        arr_oth = np.array(others, dtype=np.float64)
        v_s1 = vals[s1]
        v_s0 = vals[s0]
        # Rank descending (1 = largest of 6)
        order_desc = sorted(runs, key=lambda r: vals[r], reverse=True)
        rank_desc = order_desc.index(s1) + 1
        oth_mean = float(arr_oth.mean())
        oth_std = float(arr_oth.std(ddof=1)) if arr_oth.size > 1 else 0.0
        oth_med = float(np.median(arr_oth))
        oth_mad = float(np.median(np.abs(arr_oth - oth_med)))
        z_vs_others = float((v_s1 - oth_mean) / oth_std) if oth_std > 1e-15 else 0.0
        is_strict_max = bool(v_s1 > arr_oth.max())
        is_strict_min = bool(v_s1 < arr_oth.min())
        summary[m] = {
            "values": vals,
            "xwide_seed1": v_s1,
            "xwide_seed0": v_s0,
            "ratio_s1_over_s0": float(v_s1 / v_s0) if abs(v_s0) > 1e-15 else None,
            "diff_s1_minus_s0": float(v_s1 - v_s0),
            "others_min": float(arr_oth.min()),
            "others_median": oth_med,
            "others_max": float(arr_oth.max()),
            "others_mean": oth_mean,
            "others_std_ddof1": oth_std,
            "others_mad": oth_mad,
            "z_s1_vs_5_others": z_vs_others,
            "s1_rank_desc_of_6": rank_desc,
            "s1_is_extreme": is_strict_max or is_strict_min,
            "s1_extreme_side": "max" if is_strict_max else ("min" if is_strict_min else "interior"),
        }

    # Identify top descriptive extremes (|z| >= 2.0 or notable ratio vs xwide_seed0)
    extremes_by_z = sorted(
        metric_names,
        key=lambda m: abs(summary[m]["z_s1_vs_5_others"]),
        reverse=True,
    )
    extremes_vs_s0 = sorted(
        [m for m in metric_names if summary[m]["ratio_s1_over_s0"] is not None and summary[m]["xwide_seed0"] > 0],
        key=lambda m: abs(math.log(max(abs(summary[m]["ratio_s1_over_s0"]), 1e-12))),
        reverse=True,
    )

    return {
        "note": (
            "Descriptive comparison across n=6 heterogeneous checkpoints (widths 256/512/1024; "
            "ordinary vs schedule replay). z_s1_vs_5_others is a descriptive effect-size index, "
            "NOT a formal significance test, and static weight outliers are NOT causal proof."
        ),
        "metrics": summary,
        "top_15_by_abs_z_vs_5_others": [
            {
                "metric": m,
                "xwide_seed1": summary[m]["xwide_seed1"],
                "xwide_seed0": summary[m]["xwide_seed0"],
                "ratio_s1_over_s0": summary[m]["ratio_s1_over_s0"],
                "others_min": summary[m]["others_min"],
                "others_max": summary[m]["others_max"],
                "z_s1_vs_5_others": summary[m]["z_s1_vs_5_others"],
                "s1_extreme_side": summary[m]["s1_extreme_side"],
            }
            for m in extremes_by_z[:15]
        ],
        "top_15_by_log_ratio_vs_xwide_seed0": [
            {
                "metric": m,
                "xwide_seed1": summary[m]["xwide_seed1"],
                "xwide_seed0": summary[m]["xwide_seed0"],
                "ratio_s1_over_s0": summary[m]["ratio_s1_over_s0"],
                "z_s1_vs_5_others": summary[m]["z_s1_vs_5_others"],
                "s1_extreme_side": summary[m]["s1_extreme_side"],
            }
            for m in extremes_vs_s0[:15]
        ],
    }


def main() -> None:
    torch.set_num_threads(2)
    t_start = time.time()
    checkpoints_out: dict[str, dict[str, Any]] = {}
    for run in RUNS:
        print(f"[inspect] Loading {run} (CPU, mmap=True)...", flush=True)
        res = inspect_single_checkpoint(run)
        checkpoints_out[run] = res
        le = res["loop_emb"]
        p3 = le["per_pass"][2]
        print(
            f"  done in {res['inspection_seconds']:.2f}s | d={res['model_cfg']['d_model']} "
            f"step={res['step']} | pass3_l2={p3['l2']:.4f} (rel={p3['rel_l2_to_mean']:.3f}, "
            f"z={p3['z_l2_within_ckpt']:+.2f}) | p2->p3 cos_dist={le['consecutive_transitions'][1]['cos_dist_raw']:.4f} "
            f"| p3 mean_cos_dist={p3['mean_cos_dist_to_others_raw']:.4f}",
            flush=True,
        )

    comparisons = compute_cross_checkpoint_comparisons(checkpoints_out)
    payload = {
        "metadata": {
            "script": str(Path(__file__).resolve()),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "device": "cpu_only",
            "mmap": True,
            "forward_inference_run": False,
            "training_run": False,
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "total_seconds": round(time.time() - t_start, 3),
            "caveat": (
                "Static parameter comparisons across 6 checkpoints (3 widths, 2 curriculum schedules). "
                "Descriptive only; cannot establish or rule out causal mechanisms without interventions."
            ),
        },
        "runs": RUNS,
        "checkpoints": checkpoints_out,
        "cross_checkpoint_comparisons": comparisons,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[saved] {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes) in {time.time() - t_start:.2f}s")


if __name__ == "__main__":
    main()
