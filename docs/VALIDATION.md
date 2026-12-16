# Current release validation (16 December 2026)

- Verified all four new checkpoint SHA-256 values against the author-supplied prefixes;
  the complete manifest/checksum list now contains 40 unique filenames.
- Parsed all result/history JSON files and checked the principal exact counts,
  including frontier8_xwide_anypath_seed1 D8 = 1336/1821, frontier8_wide_anypath_sched1024_seed0 D8 = 38/1821, and frontier8_xwide_anypath_seed1 D1 = 706/1792.
- Checked that the frontier8_wide_anypath_sched1024_seed0 configured unlock steps and recorded schedule events match
  the full preselected original-width-1024 schedule.
- The 85 tracker IDs and original 68 checkboxes remain intact. frontier8_xwide_anypath_seed1/frontier8_wide_anypath_sched1024_seed0 completion
  is separately confirmed by released artifacts: 70 completed activities, 27
  principal run directories mapped, and no remaining training follow-ups.
- Regenerated the two current width figures from the retained results/settings;
  the supplied numerical artifacts and original checkpoint bytes were preserved.
- Scanned source/notebooks and checkpoint pickle metadata without executing pickle
  payloads. Original training-core byte comparisons remain part of the release audit.
  No training or new model inference is performed by these publication checks.
- Paper files are unchanged in this artifact release; the author is preparing a separate manuscript revision.

Useful checks:

```bash
python scripts/verify_results.py
python scripts/verify_catalog.py
python scripts/verify_artifact_naming.py --zenodo
python scripts/verify_checkpoints.py checkpoints
```

The publication manifest records hashes for all prepared repository files.
Metadata consistency checks and AI-assisted audits are not independent human peer review.

Patch release: restored the original v12 training module byte-for-byte from the supplied ZIP, added the author-supplied single-move transcript, and corrected only the standalone diagnostic legality field. Historical numerical JSON and all checkpoint bytes remain unchanged. The transcript contains a summary and is not presented as raw stdout. No new training or inference was run.
