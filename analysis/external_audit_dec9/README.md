# Supplemental exact-count audit

Archived JSON/CSV outputs and scripts from the earlier code/data audit. Private root paths were replaced by repository-relative resolution. Run scripts from the repository root; generated output goes to `generated/external_audit/`.

`reproduce_math.py` and `reproduce_sensitivity.py` use archived counts and do not train. Runtime/role checks construct/load the complete exact table and may evaluate downloaded trusted checkpoints; `reproduce_runtime.py --no-inference` skips the model evaluations. Run runtime before the role check to create its cache. The optional code-ZIP hash comparison in the math script skips ZIPs absent from the Git tree, which stores expanded source; archive hashes are recorded in docs/CODE_ARCHIVE_INDEX.json.

These are AI-assisted audit artifacts, not independent human peer review. They do not establish a universal scaling law or minimum-width requirement.
