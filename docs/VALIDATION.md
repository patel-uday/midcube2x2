# Release-preparation checks

The following were executed locally before publishing this snapshot:

- Parsed 114 Python files and validated four notebook structures and 46 code cells, including embedded Python written by notebook magic cells. This was a syntax/format check, not full notebook training execution.
- Confirmed 79 extracted historical Python modules were byte-identical to their versioned-archive sources.
- Parsed archived result/history JSONs and verified the principal exact counts: four ordinary width-256/512 D8 runs at 0/1,821; width 1024 D8 at 1,538/1,821 and D9 at 31/1,820; the waypoint run at 10/1,821 under its configured waypoint rule.
- Ran the original v11 core tests using an independently constructed exact cached table: all passed.
- Built the table again from scratch using the new bounded-memory utility: all 3,674,160 states, the published distance histogram, and move closure checks passed.
- Ran the new checkpoint-evaluation helper on the waypoint checkpoint, on GPU with batch 16: 1,821 D8 pairs, 10 exact three-move waypoints, zero true midpoints. No training was started.
- Scanned the selected public text/notebook files for common credential formats, notification URLs, and personal home-directory paths. No matches remained. Inspected pickle metadata strings in all 36 checkpoint assets without executing pickle payloads; no matches were found there either. These targeted checks cannot guarantee the absence of every possible sensitive value.

The four Downloads notebook copies had identical cell source to the corresponding archived notebooks. All originals remain outside this repository and were not modified. Prepared public copies retain scientific logic while removing documented nonessential notebook metadata and stale presentation instructions.

The earlier paper/code audit and the current release checks are separate from independent human peer review. No historical training run was repeated. Full training and every mechanism/probe analysis were not rerun.
