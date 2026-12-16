# Corrective archive inventory

The first publication reviewed four loose notebook files and failed to inventory archive-contained notebook revisions thoroughly. That was an incomplete check. The repository was corrected in place to preserve its URL and existing model downloads.

## Exact supplied release-folder snapshot

- 787 files inventoried and hashed.
- 43 ZIP containers inspected, with 862 archive members inventoried. Relevant nested source/notebook text was checked rather than relying only on ZIP filenames.
- Eight distinct notebook source versions across 21 loose/archive locations. The recovered set includes run 3 and three earlier archive revisions of other notebooks.
- Thirty-nine `.pt` files in the folder: pickle metadata strings inspected without executing pickle payloads; large tensor payloads were not interpreted as text.
- Text/source/log files scanned for common credential patterns and private home paths. Detected webhook URL matches were example placeholders. Private paths and operational logs remain excluded/generalized in the public copy.
- PDF text and metadata extracted/scanned; DOCX XML scanned; NumPy archive array names/shapes/dtypes inspected with pickle disabled; safetensors headers inspected; PNG readability checked. This is not visual certification of every page/image or a proof against every possible sensitive string.
- One old file named `paper_v3_latex_source.zip` is not a readable ZIP. This exception is recorded; it is not silently counted as successfully inspected. The v4.4 source ZIP was readable at the initial audit; the previously published source folders remain available and the next manuscript revision is pending.

The exact folder includes backups, duplicated code/workspaces, private conversations, compiled caches and operational/session logs. They were inventoried but are not all appropriate public research artifacts. Publication is therefore a curated, documented selection rather than an indiscriminate upload of every local file.

## Published organization

The [notebook provenance](NOTEBOOK_ARCHIVE_PROVENANCE.json) records every retained notebook source version. The [code archive index](CODE_ARCHIVE_INDEX.json) records source ZIP hashes and expanded directories. A v3 archive was additionally recovered from the previously supplied project-parent folder and is explicitly labelled as outside the exact release-folder ZIP set.

The [tracker catalog](../experiments/README.md) links completed work to available code, results, analyses and models. [Availability notes](../experiments/ARTIFACT_GAPS.md) distinguish exact original evidence from related later checks, missing generated arrays and private historical notes. A tracker completion flag is never used to fabricate an absent artifact.

No claim is made that every file ever present on a remote cloud machine survives in this local snapshot. No new training was performed. frontier8_xwide_anypath_seed1/frontier8_wide_anypath_sched1024_seed0 are now complete; final manuscript revisions may continue. Unchecked historical ideas are not an additional experiment agenda.
