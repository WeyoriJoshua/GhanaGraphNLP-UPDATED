# GhaTrust Paper 4 — P4_03 Group-Aware Risk–Coverage and Calibration

## Inputs
Copy the **completed** `P4_02_confidence_evidence.csv` from P4_02 into `inputs/`.

## Run in PowerShell (project root)

```powershell
python -m pip install -r requirements.txt
.\RUN_SMOKE.ps1
.\RUN_FULL.ps1
```

If execution policy blocks PowerShell, execute Python directly:

```powershell
python scripts/run_p4_03.py --evidence inputs/P4_02_confidence_evidence.csv --output outputs/p4_03_smoke --bootstrap 10 --max-queries 60
python scripts/run_p4_03.py --evidence inputs/P4_02_confidence_evidence.csv --output outputs/p4_03_full --bootstrap 200 --export-query
```

No CUDA or encoder loading required. Full run may take a few minutes depending on CPU.

## Results
- `RUN_STATUS.json`: completeness and scientific scope
- `macro_summary.csv`: macro task-weighted accuracy, risk, AURC, calibrated Brier/ECE diagnostics
- `task_risk_coverage.csv`: fold-weighted AURC by language-direction and method
- `fold_risk_coverage.csv`: candidate-pool-specific ranking results
- `coverage_points.csv`: within-fold/task margin-ranked risks at 10%, 25%, 50%, 75%, 100% coverage
- `task_calibration.csv`: cross-fold isotonic probability diagnostics
- `fold_calibration.csv`: calibration diagnostics within individual fold/task candidate pools
- `crossfold_threshold_policies.csv`: raw-margin threshold selected from other folds; held-out fold policy realization
- `group_bootstrap_aurc.csv`: within-task cluster bootstrap for four primary models
- `crossfit_query_confidence.csv`: optional query-level crossfold mapping (large)

## Important statistical limitations
**All outputs are exploratory, grouped development out-of-fold evidence, not independent confirmation.**
Crossfold calibration uses disjoint group folds for estimating calibration curves, but does not undo earlier study-wide model selection. It is **not** a formal selective-risk guarantee. Calibration confidence refers to empirical retrieval correctness, not ground-truth semantic equivalence. Margin-ranked coverage is a retrospective oracle-rate selection *of fixed fraction*, not a deployable risk-controlled threshold. Crossfold raw-margin thresholds are deployable in principle but may realize widely varying acceptance rates because folds and languages differ. Macro outcomes are equally weighted across 10 language-direction tasks, not query-weighted pooled totals. Group bootstrap is cluster-aware, but paper-ready inferential significance requires explicit comparison protocols and an independent protected test.
