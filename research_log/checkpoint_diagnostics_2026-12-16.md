# Completed checkpoint diagnostics and manuscript v4.10.1

16 December 2026. No new training. Original benchmark counts, weights and the
85-row historical training catalog remain unchanged; abandoned experiments are
not relabelled as future commitments.

The reviewer prompted a prominent directed-inverse split caveat, a rebalanced
202-word abstract with the two label-depth effects, narrower ablation wording,
and removal/movement of repeated figures, the 200-pair U2 description, duplicate
hardware history and limitations text. The named paper is 29 pages rather than 32.

Follow-up RNG20261227 samples 128 held-out-G pairs per D2,3,4, common to both
width-1024 checkpoints (3,37,91 unique displacements). Normal/ablated seed1 final
successes: 128/122,128/120,125/121; seed0:128/127,128/124,128/110. No final outputs
copy A. On the prior D8 screen, removal copies A in 0/64 for either seed and leaves
median sticker disagreement 15 versus 17 normally. This excludes a literal
constant-A response on these samples, not every input-conditioned bias.

Schedule-replay Hamming and MAP give 40 and 57 D8 successes with overlap 38.
Of 47 MAP rescues beyond raw accuracy, 28 also pass Hamming; changes to the chosen
correct MAP target involve 1/2/3/4 corners in 25/17/4/1 pairs. These are not minimum
corner distances to the full valid-midpoint set. Individual records are archived.

Scripts, samples, result tables, caches and validation accompany source release
v0.4.0. A selective ablation is not presented as a uniquely identified circuit or
as the cause of the D8 width gap. AI review is not independent human peer review,
and no journal decision or arXiv submission is implied.
