# Known behavior and interpretation limits

1. **Sampler mixture.** The historical cube sampler concatenates the uniform component before the natural component, rejects endpoints outside the permitted bucket, keeps the first n accepted candidates, and only then shuffles. Consequently its nominal 50/50 mixture is biased toward the uniform component. Full-range audit draws were approximately two-thirds uniform; the proportion varies with microbatch size, minimum/maximum distance and rejection. The relevant historical cube versions preserve this behavior. This statement does not assert the same effective distribution for the separate control-puzzle samplers or targeted replay settings. A repaired sampler would require a separately versioned experiment, not a silent replacement for seed replication.

2. **Held-out position roles.** Position bucket 8 is excluded as a training input endpoint, but may appear as a final or intermediate supervised target. The displacement holdout is a separate restriction on training input A^-1 B.

3. **Curriculum gate sets.** Each distance uses a fixed 512-pair gate set built with seed 999. Unlocking D8 means the preceding gate passed or timed out; it does not mean D8 passed its gate.

4. **Accumulation and precision.** Equal effective batch size does not make microbatch accumulation exactly identical. The sampler is called separately per microbatch and fp16 arithmetic differs. Inference batch size and hardware can also change a few predictions. Historical source comments promising otherwise should not be read as a guarantee.

5. **Sample uncertainty is not seed uncertainty.** Pair-level intervals do not measure training-run variation. Width 1024 has one completed run in this snapshot. Sparse and repeated displacements require further sampling caveats, as discussed in the paper.

6. **Width is coupled to training.** Larger width changes parameters and compute, and its adaptive curriculum may unlock distances earlier at a different learning rate. No universal minimum width, universal D8 cap, or stable twofold scaling law is established.

7. **Memory.** The original full-frontier BFS has a much larger peak working set than the stored table. A training quick-test flag does not remove this requirement. The separate bounded-memory table/checking tools do not modify the archived training algorithm.

8. **Historical artifacts.** Old notebooks and versioned source may include observations/hypotheses from early runs. They are not current universal claims. Follow-up presets are included before their results; their presence does not imply completion.
