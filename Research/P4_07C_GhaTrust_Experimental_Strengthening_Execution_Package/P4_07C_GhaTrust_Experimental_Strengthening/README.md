# P4_07C — GhaTrust Experimental Strengthening (validation-only)

## What this package establishes
- Adds a paired **cluster bootstrap** over the recorded 4,155 validation queries (1,133 recorded group-key clusters; 1,000 replicates). CIs are descriptive, post-development-selection intervals, not independent confirmatory uncertainty bounds.
- Reproduces the observed gap: 0.4091 percentage points (`graph` vs `text`), with an exploratory 95% interval of approximately −0.05 to +0.84 pp.
- Provides a **NEW post-hoc active permutation diagnostic**. The original frozen `permuted` configuration has alpha = 0; the diagnostic keeps the entire frozen experiment unchanged, but evaluates an additional **nonzero alpha = 0.01** permutation score. The diagnostic is NOT the originally selected method, NOT a replacement for frozen controls, and NOT an independent evaluation.
- No test data are supplied; both scripts check split and source hashes, and the active experiment reads TRAIN and VALIDATION only.

## Windows / PowerShell
Unzip package, open PowerShell inside `P4_07C_GhaTrust_Experimental_Strengthening`:

```powershell
.\RUN_STATISTICS.ps1
.\RUN_PERMUTATION_SMOKE.ps1
.\RUN_ACTIVE_PERMUTATION_E5.ps1
```

- `RUN_STATISTICS`: should reproduce the attached descriptive statistics.
- `RUN_PERMUTATION_SMOKE`: quick code-path test using synthetic hash embeddings and a limited subset, **not publishable evidence**.
- `RUN_ACTIVE_PERMUTATION_E5`: full optional CUDA experiment; requires pinned Hugging Face E5 snapshot and the local Python dependencies. It may require a GPU. This was **not run here**: only smoke and existing-evidence statistics have been verified. If your E5 is installed, use this to obtain the new post-hoc control results.

### Upload afterward
`outputs/active_permutation_e5/RUN_STATUS.json` and `outputs/active_permutation_e5/ACTIVE_PERMUTATION_DIAGNOSTIC.csv`.

## Important limitations
1. Historical `permuted` control was inactive and duplicate of `text` because its graph alpha was exactly 0. This package does not rewrite history.
2. A post-hoc validation diagnostic cannot establish a formal statistical risk guarantee, repair possible selection bias, or authorize a holdout evaluation.
3. The current 2,243 candidate-test rows are **not included and remain unaccessed**.
4. A group bootstrap accounts approximately for within-group dependence in observed validation queries, but does not correct model-selection bias, domain shift, or all language hierarchy dependence. Interpretation is exploratory.
5. The script imports byte-verified source components from the pinned P4_06D code and validates the source CSV SHA-256 hashes.
