# GhaAdaptiveGraph — P3_04 Integrated Structural Attribution + Gate Diagnostics

**Status: executable research package; CPU hashed-feature smoke tests passed. Full pretrained-E5 GPU results have NOT been run here.**

One command carries out both recommendations arising from the independent P3_03 audit:

1. **Memory-efficient R-GCN** for unfinished structural controls (`rewired` third seed and all `no_edges` seeds). The R-GCN message equation is unchanged; a regression test confirms matching forward outputs and gradients versus the legacy edge-wise matrix multiplication. New CUDA training nevertheless involves a different operation order and may yield small numerical differences.
2. **Direct adaptive-gate diagnostics:** re-evaluate gated checkpoints after forcing the learned gate to 0, 1, or 0.5, inspect its empirical activation distributions by language and side, and quantify per-query correction/harm versus E5 and ungated R-GCN. These are *post-hoc interventions on already-trained weights*, not retrained gate-ablation models.

The implementation also computes per-seed, query-matched original-minus-rewired and original-minus-no-edge contrasts with overlap-group bootstrap uncertainty. Across-seed differences are reported descriptively, not as independent language/dataset replications.

## Important: Locate your original P3_03 outputs

P3_04 **does not overwrite** the historical `p3_03_full_e5` folder. It reads it via `--existing-root` to verify and reuse the five completed original/rewired runs, then runs the missing configurations into a **new** output folder. Each old result must have `CONFIG.json`, `RUN_STATUS.json`, `all_task_metrics.csv`, `all_query_metrics.csv` and model checkpoints in each fold.

The supplied RAR audit confirmed three original-graph seeds and two rewired seeds completed successfully. The third rewired seed failed with CUDA out-of-memory. No no-edge runs were present. Some archived partial folds have model checkpoints but **lack per-fold `query_metrics.csv`**; these are only reused when all required per-fold artifacts are present. Otherwise the incomplete configuration is safely re-executed. Fully completed configurations are not rerun.

If you have an extracted older output folder, use its path in `--existing-root`. It should contain subfolders such as `original_seed20261113` and `rewired_seed20261114` directly underneath it. **Do not point this option at the RAR file itself.**

### Windows setup

From the extracted `GhaAdaptiveGraph_P3_04_Integrated` directory, activate your existing Python environment:

```powershell
python -m pip install -r requirements.txt
python -c "import torch; print('CUDA:',torch.cuda.is_available()); print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python tests\test_relation_equivalence.py
```

### One complete GPU command

Change the `--existing-root` path below to the location of the real P3_03 output on your computer.

```powershell
python scripts\run_p3_04.py `
    --train inputs\train.csv `
    --existing-root "C:\Users\Admin\OneDrive\Desktop\PhD\GhaAdaptiveGraph_P3_03_Guarded_Multiseed_One_Command\GhaAdaptiveGraph_P3_03\outputs\p3_03_full_e5" `
    --output outputs\p3_04_integrated `
    --backend e5 `
    --model intfloat/multilingual-e5-base `
    --device cuda `
    --outer-folds 3 `
    --inner-folds 2 `
    --models text,sage,rgcn,gated_rgcn `
    --epochs 6 `
    --train-max-batches 16 `
    --batch-size 128 `
    --encoder-batch 32 `
    --max-vocab 6000 `
    --max-tokens 12 `
    --width 64 `
    --lr 0.0003 `
    --em-iters 20 `
    --bootstrap 300 `
    --seeds 20261113,20261114,20261115 `
    --controls original,rewired,no_edges
```

**Rerun the same command** if interrupted. A valid completed run is reused; compatible completed partial folds can be imported into a fresh output copy; otherwise only missing runs/folds execute. The runner compares the historical configuration and dataset hash and refuses to silently reuse mismatched results. If the old path cannot be found, it fails rather than silently training all nine configurations. To explicitly consent to a full rerun, append `--allow-full-rerun`.

### CPU quick smoke test (small hashed corpus, NOT research evidence)

```powershell
python scripts\run_p3_04.py --train inputs\train.csv --output outputs\smoke_local --existing-root outputs\nonexistent_legacy --seeds 42 --controls original,rewired,no_edges --backend hash --device cpu --outer-folds 2 --inner-folds 2 --epochs 1 --train-max-batches 1 --batch-size 16 --encoder-batch 16 --max-pairs-per-language 12 --max-vocab 250 --width 16 --em-iters 0 --bootstrap 10 --allow-full-rerun
```

## Main outputs

- `FINAL_STATUS.json` — independent completion status, reused and fresh runs.
- `RUN_REGISTER.csv` — each control/seed, original run location, provenance, runtime, return code.
- `per_seed_macro.csv`, `descriptive_summary.csv` — equal-task macro Success@1, seed spread.
- `structural_analysis/within_seed_structural_contrasts.csv` — original versus rewired/no-edge per seed, query-paired group-bootstrap intervals, correction and harm counts.
- `structural_analysis/across_seed_structural_descriptive.csv` — across-seed summaries (descriptive only).
- `gate_diagnostics/per_seed_gate_ablation_macro.csv` — learned/forced gate rankings at fixed checkpoints.
- `gate_diagnostics/all_gate_activation_summary.csv` — means, quantiles and saturation fractions for learned gate activations by language, query/candidate side, and role.
- `gate_diagnostics/<control>_seed<seed>/gate_query_diagnostics.csv` — query-level learned, forced-open, forced-closed and fixed-half results, baseline references, and gate values.
- `gate_diagnostics/<control>_seed<seed>/gate_ablation_bootstrap.csv` — paired grouped intervals for posthoc ablations.
- `gate_diagnostics/<control>_seed<seed>/gate_behavior_by_activation_band.csv` — activation-band associations with gains/harms relative to E5 and ungated R-GCN.

You may upload `FINAL_STATUS.json`, `RUN_REGISTER.csv`, `descriptive_summary.csv`, the `structural_analysis` folder, and the `gate_diagnostics` folder. **Exclude `.pt` checkpoints** from the initial share unless a weight-integrity audit is requested separately.

## Research boundaries

- Original graph is **training-derived bilingual token co-occurrence**, not word-alignment evidence or the original Paper 1 heterogeneous sentence-token graph.
- The current rewiring permutes source endpoints within each relation and preserves endpoint marginals, but may generate duplicate edges or self-loops; it is not an exact simple-graph degree-preserving counterfactual.
- `no_edges` removes message edges but leaves graph node embeddings and model capacity; the separately trained text-only adapter is an additional control.
- The `gate_off`, `gate_on`, `gate_half` variants use the **same checkpoint** as learned gating and are **not re-trained** under those constraints. Report as sensitivity analyses, not proof of gating's causal benefit.
- Original/rewired/no-edge contrasts are across matched seeds and task pools but remain development-only; no genuinely protected external test, independent linguistic judgments, or nested GNN hyperparameter search has been performed.
- Fixed fusion coefficient and IBM1-style lexical baseline are exploratory and are not asserted to reproduce Paper 2's tuned fusion or Paper 1's lexical EM20 exactly.
