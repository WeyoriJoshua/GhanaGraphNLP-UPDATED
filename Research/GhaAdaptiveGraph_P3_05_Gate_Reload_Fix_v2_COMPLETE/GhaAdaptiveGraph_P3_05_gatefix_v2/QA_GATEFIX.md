# P3_05 Gate Reload Fix v2: QA

- 7/7 `unittest` cases passed (6 original invariants + 1 new checkpoint reload regression).
- `compileall` passed for Python scripts and tests.
- CPU hash end-to-end execution completed original, cross_removed, no_edges, typed_rewired configurations with two outer folds each (separate smoke outputs).
- Resume successfully recognized compatible completed folds.
- Checkpoint state equality and shared-graph inference yielded zero top-1 mismatches in every smoke fold.
- GPU execution not available in this environment. The user's CUDA failure was not replicated directly; inferred likely trigger is numerical variation in repeated graph scatter reductions.
- Existing failed output must be preserved; new runner version uses separate output/configuration hash.
