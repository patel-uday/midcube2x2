# Saved-checkpoint diagnostic supplement

This folder accompanies manuscript v4.10.1. Start with the package-root README and
CLAIMS_AND_FILES.md. The paper separates raw model outputs, external exact legal
decoding, and inference-time interventions. None of these files changes training.

The JSON files and cached scores preserve the exploratory analysis sequence.
Some initial per-pass summaries use final-midpoint validity even at early passes;
use extended_cached_results.json for the correctly supervised intermediate-depth
score. reversal_valid values require reversal_split_audit.json: most reversed
displacements move into training buckets. Never interpret the unstratified gap
as endpoint asymmetry. Additional D1/intervention analyses are in
additional_inspections/. The paper's methods and limitations take precedence over
stronger hypotheses in exploratory working notes, which are not public evidence.
