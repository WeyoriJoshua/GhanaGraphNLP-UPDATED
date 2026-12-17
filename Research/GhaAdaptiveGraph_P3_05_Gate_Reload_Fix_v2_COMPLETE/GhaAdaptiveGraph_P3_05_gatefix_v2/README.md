# P3_05 GATE RELOAD FIX v2 — read first

The first P3_05 release can stop with `Gate learned reloaded inference mismatch 1 query hits`. This revised package shares a single trained graph aggregation across original/reloaded and post-hoc inference, strictly checks checkpoint identity, and logs independent recomputation drift. See `QA_GATEFIX.md` and `README.md` for the science protocol and limitations. The full launcher now writes `outputs/p3_05_full_gatefix_v2` to preserve older results.

If the original P3_05 is already installed and has cached E5 embeddings, **use the smaller patch ZIP** instead of this stand-alone full ZIP. That preserves the old cache without copying it. The full ZIP otherwise re-encodes E5 using its own cache directory.

# GhaAdaptiveGraph — P3_05 decisive structural and gate verification

This is a **single-entrypoint, fold-resumable development experiment**. It is a new research estimator, not a claimed reproduction of P3_04 performance. The earlier P3_03/P3_04 results are intentionally preserved and never overwritten.

## Scientific motivation

The P3_04 audit found: R-GCN approximately 50.840% mean Success@1 on authentic edges versus 50.779% with no edges; GraphSAGE and R-GCN remained competitive after rewiring; post-hoc forced-open gating outperformed learned gating. Those are **development findings**, not evidence of causal bilingual graph usefulness. P3_05 tests three alternative explanations: trainable model capacity, authentic typed topology, and whether a trained gate helps.

## What is new relative to P3_04

- **CapacityMLP**, a graph-free, token-vocabulary-matched control with **exactly the same trainable tensor shapes and parameter count as R-GCN**. All four width×width matrices participate in computation. It receives the same frozen E5 embeddings, same outer-train vocabulary, same train pairs, and same gradient budget. It does **not** use graph neighbors. It does have a different inductive bias, so parameter count alone is not an absolutely perfect causal control.
- **Typed degree-preserving rewiring**, using simple-graph double-edge switches. It preserves each of four binary relation-specific directed in-/out-degree sequences and the existing reciprocal paired relation structure, without generating self-loops or duplicate typed edges. It does **not** preserve frequency-weighted multigraph degrees, because the graph learner operates on unique typed edges without using edge-frequency weights.
- Additional controls **cross_removed** (retain within-language co-occurrence but remove types 2 and 3) and **no_edges** (same train-only vocabulary; zero message-passing edges).
- **Two independent typed rewires per seed** (each full fold uses a reproducible independent switching seed), for 3 seeds × 5 structural configurations = 15 configurations and 45 outer-fold evaluations.
- **Retrained gate comparison**: learned `gated_rgcn`, separately trained `fixedhalf_rgcn` (gate = 0.5), separately trained ungated `rgcn` (gate=1), plus three **post-training** off/half/open interventions for diagnosis only.
- **One ranking function** for regular, reloaded, and gate-intervention inference. Learned-gate checkpoint reloading must reproduce 100% of the top-1 decisions or the fold fails.
- **On-disk frozen embedding cache**, shared across models, folds, seeds and controls. Cached embeddings are derived from frozen E5 without fitting on evaluation labels. Cache hashes include the corpus content and model ID.
- **Fail-closed checks** on losses, gradients, weights, inference vectors and similarities; atomic finished-fold markers, checkpoint SHA-256 hashes for resume, and group-leakage checks.

## Windows prerequisites

Open PowerShell inside the extracted `GhaAdaptiveGraph_P3_05` folder with your virtual environment active:

```powershell
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

The CUDA check must be `True`. If CUDA is missing, install a CUDA-enabled PyTorch build appropriate to your environment from the official PyTorch instructions before running the full study. Avoid accidentally replacing an existing compatible GPU installation with a CPU-only build.

Run **one command** for the entire study:

```powershell
.\RUN_FULL.ps1
```

If PowerShell execution policy blocks `.ps1` files, run the equivalent explicit Python command documented in `RESEARCH_PROTOCOL.md`. Do not change the output directory to a P3_03 or P3_04 folder.

For a local software smoke test (NOT publishable outcomes):

```powershell
.\RUN_SMOKE.ps1
```

## Check progress and resume

Use:

```powershell
Import-Csv outputs\p3_05_full_gatefix_v2\RUN_REGISTER.csv | Format-Table name,status
Get-Content outputs\p3_05_full_gatefix_v2\FINAL_STATUS.json
```

You can rerun the identical `RUN_FULL.ps1` command after interruption. Only fully verified completed **outer folds** are skipped. A configuration/runner hash mismatch, missing output file or checkpoint checksum mismatch causes an explicit failure rather than silent reuse. New experiment definitions require a **new output directory**.

If GPU memory becomes insufficient, do not overwrite the experiment. Create a copy of `RUN_FULL.ps1`, change `--batch-size` to 64 or 96, and use an entirely new `--output` directory. This constitutes a **different training-budget configuration** if the maximum number of batches is unchanged, and must be reported separately.

## Expected outputs

The output tree includes:

- `FINAL_STATUS.json` and `RUN_REGISTER.csv`: completion and source hashes.
- `per_configuration_macro.csv`, `control_descriptive.csv`, `all_task_metrics.csv`: descriptive retrieval performance.
- `paired_structural_and_gate_contrasts.csv`, `seed_level_effects.csv`: within-seed paired bootstrap intervals and across-seed mean/spread; **do not treat seed counts as independent datasets**.
- `gate_behavior_by_band.csv`: descriptive association between gate magnitude and individual retrieval corrections/regressions.
- `control_seed/outer_XX/`: exact graph stats, `training_histories.csv`, resource and parameter counts, checkpoint files, inner-fold integrity, `query_metrics.csv.gz` and the reloaded-gate ranking QA check.
- `outputs/p3_05_e5_cache/`: frozen E5 vectors shared across all future configurations using the same cache identity.

For an upload-based independent audit, ZIP `FINAL_STATUS.json`, `RUN_REGISTER.csv`, the five root-level summary CSVs, and all `outer_XX/INTEGRITY.json`, `graph_stats.json`, `gate_recheck.json`, `task_metrics.csv` and `query_metrics.csv.gz`. Large `.pt` checkpoints may be provided separately if checkpoint numerical inspection is needed.

## Important evidence boundaries

This is not a held-out prospective test; it uses three grouped development folds. The bilingual token network is derived from sentence co-occurrence and paired-sentence co-occurrence, **not verified word alignment** and **not the original Paper 1 sentence–token graph**. Only one observed positive per pair is assumed; alternative valid translations are not judged. Hyperparameters are prespecified rather than inner-fold tuned. Scores must not be compared numerically with earlier papers under differing candidate pools. Separate retraining and structural perturbations strengthen a mechanism argument but cannot by themselves prove a broad causal or linguistically meaningful graph effect.
