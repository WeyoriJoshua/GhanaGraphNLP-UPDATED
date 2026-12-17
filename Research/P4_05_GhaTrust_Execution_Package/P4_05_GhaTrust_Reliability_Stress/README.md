# Paper 4 — P4_05: GhaTrust Reliability Stress Audit

## Scope
Retrospective audit of fixed P4_04 policies on the original P4_03 grouped out-of-fold evidence. No retraining, no true distribution-shift data, and **no formal risk-control claim**. A perturbation of the numerical margin is a diagnostic, not a replacement for testing on actual shifted texts.

## Input files
- `inputs/fold_risk_control.csv` — supplied with this package, from P4_04.
- `inputs/crossfit_query_confidence.csv` — **copy from P4_03** `outputs/p4_03_full/crossfit_query_confidence.csv` (not included because it is approximately 59 MB).

## Windows PowerShell
Open the extracted `P4_05_GhaTrust_Reliability_Stress` folder in PowerShell, then:

```powershell
python -m pip install -r requirements.txt
Test-Path .\inputs\crossfit_query_confidence.csv
.\RUN_SMOKE.ps1
.\RUN_FULL.ps1
```

If `Test-Path` prints `False`, locate the file under your `PhD` directory using `Get-ChildItem ... -Recurse -Filter crossfit_query_confidence.csv`. Copy it into `inputs` without renaming. Never run FULL before smoke passes.

Direct Python equivalent:

```powershell
python scripts/run_p4_05.py --confidence inputs/crossfit_query_confidence.csv --policies inputs/fold_risk_control.csv --output outputs/p4_05_full --bootstrap 100 --noise-reps 20
```

## Outputs
- `verified_fold_policy.csv`: recomputed counts, query risk and group-any-error risk, checked against P4_04
- `threshold_transfer_stability.csv`: threshold and coverage variation across held-out folds
- `group_size_sensitivity.csv`: multiple-query-group prevalence; group-risk versus query-risk differences
- `task_reliability.csv` and `language_disparity.csv`: direction- and language-wise metrics
- `language_coverage_gaps.csv`: max-minus-min language coverage
- `cluster_uncertainty.csv`: descriptive group-cluster bootstrap intervals
- `margin_perturbation_diagnostic.csv`: numerical confidence-score sensitivity only
- `RUN_STATUS.json`, `P4_05_REPORT.md`

## Interpretation safeguards
1. Selection thresholds are taken from P4_04; evaluation labels are not used to fit thresholds in this script.
2. Fold-level rows are not independent replicated studies; threshold comparison is descriptive.
3. No accepted cases produce undefined selective risk, not zero risk.
4. Scores are derived from task-specific candidate pools; do not compare raw margin thresholds across languages or directions.
5. The same historical development data informed model design: **not independent external confirmation**.
6. Repeated queries, multiquery groups, and absent deployment exchangeability prevent interpreting observed rates as guaranteed error control.
7. Actual distribution shift requires new or realistically altered source texts plus re-encoding and new retrieval runs; not performed here.
