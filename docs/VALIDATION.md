# Release-preparation checks

The following describe the initial snapshot checks; the corrective audit below supersedes its incomplete notebook inventory:

- Parsed 114 Python files and validated four notebook structures and 46 code cells, including embedded Python written by notebook magic cells. This was a syntax/format check, not full notebook training execution.
- Confirmed 79 extracted historical Python modules were byte-identical to their versioned-archive sources.
- Parsed archived result/history JSONs and verified the principal exact counts: four ordinary width-256/512 D8 runs at 0/1,821; width 1024 D8 at 1,538/1,821 and D9 at 31/1,820; the waypoint run at 10/1,821 under its configured waypoint rule.
- Ran the original v11 core tests using an independently constructed exact cached table: all passed.
- Built the table again from scratch using the new bounded-memory utility: all 3,674,160 states, the published distance histogram, and move closure checks passed.
- Ran the new checkpoint-evaluation helper on the waypoint checkpoint, on GPU with batch 16: 1,821 D8 pairs, 10 exact three-move waypoints, zero true midpoints. No training was started.
- Scanned the selected public text/notebook files for common credential formats, notification URLs, and personal home-directory paths. No matches remained. Inspected pickle metadata strings in all 36 checkpoint assets without executing pickle payloads; no matches were found there either. These targeted checks cannot guarantee the absence of every possible sensitive value.

The four Downloads notebook copies had identical cell source to the corresponding archived notebooks. All originals remain outside this repository and were not modified. Prepared public copies retain scientific logic while removing documented nonessential notebook metadata and stale presentation instructions.

## Corrective archive and tracker audit

The initial inventory missed notebook files inside ZIP archives. The exact supplied release-folder snapshot was subsequently inventoried recursively: 787 files, 43 ZIP containers and 862 archive members. This found eight distinct notebook source versions across 21 physical/archive locations, including run 3. All eight source versions are now represented. Thirty-nine checkpoint files in that folder were inspected as pickle metadata without executing pickle payloads; the 36 selected public assets remain unchanged. PDF text/metadata, DOCX XML, array names/shapes/dtypes, source/text files and image readability were checked as described in docs/ARCHIVE_AUDIT.md; this was not a visual review of every PDF page or interpretation of tensor payloads.

The corrected public notebook set passes format and syntax checks, including 102 code cells. Original archived scientific modules remain byte-identical where specified; support-file path/example-URL substitutions and notebook presentation cleanup are documented. Historical setup code was inspected, not executed.

The supplied tracker has 85 unique IDs, 68 checked and 17 unchecked. `scripts/verify_catalog.py` verifies all 25 principal run-directory mappings, all linked exact counts/model URLs, and internal navigation targets. Checkboxes and public availability are separate. Only tracker IDs 76 and 81 (E1/E2) are remaining experimental follow-ups; other unchecked ideas are not a work plan.

Missing/private historical work products are explicitly listed in experiments/ARTIFACT_GAPS.md. No missing result has been invented, and no training was launched to fill gaps.

The earlier paper/code audit and the current release checks are separate from independent human peer review. No historical training run was repeated. Full training and every mechanism/probe analysis were not rerun.
