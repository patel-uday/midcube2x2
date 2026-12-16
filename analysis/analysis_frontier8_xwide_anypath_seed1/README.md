# frontier8_xwide_anypath_seed1: retained analysis outputs

This directory contains the supplied answer-depth sample (seed 777), interval/probe
sample (seed 2026), and fresh test sample (seed 4242) for `frontier8_xwide_anypath_seed1`. The shared main
test is in [results.json](../../results/frontier8_xwide_anypath_seed1/results.json); samples must not be
silently pooled or substituted for one another.

The single_move_check.py script is retained with a portable import path. It loads trusted checkpoints and builds the full exact table; the author-supplied output is retained as [single_move_check_output.txt](single_move_check_output.txt). No inference was executed during publication.

## Historical output and corrected legality field

The supplied text is preserved byte-for-byte. It includes a prose header and a
summarized schedule-control result, so it is an author-supplied transcript rather
than a complete raw stdout log. In the historical script, the printed `legal`
field was actually `parse_ok`: it checks distinct physical corners, but can accept
mirror-image arrangements rejected by the exact distance table. On the held-out
move, 83/200 outputs parsed (41.5%), while the distance counts show only 82/200
group members, all equal to A and valid (41.0%); 118/200 are outside the group.
The other eight moves have 200/200 correct copies except bucket 8, with 198/200.

The current script reports parsing success and exact legality separately. Its
printed output will therefore differ from the retained historical transcript.
This correction is confined to the diagnostic script: the training evaluation
already combines parsing with exact group-membership checks, so the main reported
39.4% distance-1 result and the distance-8 results are unchanged.
