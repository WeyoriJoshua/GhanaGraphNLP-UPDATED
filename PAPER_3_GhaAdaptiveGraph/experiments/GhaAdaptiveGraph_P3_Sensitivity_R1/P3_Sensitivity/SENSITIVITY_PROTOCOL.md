# P3_07 targeted sensitivity — post hoc developmental analysis

This is a *new*, explicitly post hoc sensitivity suite motivated by the already-observed P3_07 graph-diffusion gap. It is NOT a confirmatory replication, a protected test, or independent linguistic validation. Do not overwrite the P3_07 reference run.

## Prespecified variants
- S1: increase whitespace token cap from 12 to 24, keep vocab=2000, diffusion_topk=12.
- S2: increase per-side fold-training vocabulary from 2000 to 4000, keep token cap=12 and diffusion_topk=12.
- S3: increase graph diffusion row-pruning topk from 12 to 24, token cap=12, vocab=2000.

All other settings are identical to P3_07, including the original blind review group exclusions, GroupKFold outer partitioning, GroupShuffleSplit inner tuning, link-support and mutual top-k filtering, IBM1 iterations, E5 backbone, candidate pools, and grouped bootstrapping. Each variant trains all lexical link hypotheses from its *own* fold training subset. Fusion coefficients are selected on inner-training validation exclusively. The graph and direct methods share the same learned link evidence within each variant. No humans were asked to validate links in this package.

## Running on Windows
Run `RUN_SENSITIVITY_SMOKE.ps1` first.
Then `RUN_SENSITIVITY.ps1 -P306Cache 'C:\path\to\p3_06_e5_cache'` from PowerShell, or omit the cache arg to allow the runner to compute/reuse a distinct local E5 cache. Each variant resumes only if its own completion hash matches.
The original P3_07 12-token/2000-vocab/12-neighbor values are **historical reference**, not recalculated in this sensitivity suite. All 3 variants must be evaluated and fully reported (favorable or not); none is selected as a new preferred method without a new protected test.

## Pre-run validation
Check source corpus SHA-256 e66315039fe1ff897b4d0869aeb689fd649198cbbe8f69f6081eb5f3b84723e5.
Check original 150 blind-review items, their 148 groups and exclusion of all 452 source group members. Check no evaluation data enters link fitting or inner fusion selection. Check identity of evaluation group split across variants before comparing.

## Comparison
Report Success@1, MRR and Recall@10, per language/direction, original and graph variants, exact chosen inner betas, and effect E5+direct minus E5+graph. Include dropout/OOV/truncation summaries. A lower gap or score increase under a variant is a sensitivity observation, not proof of a causal truncation mechanism.
