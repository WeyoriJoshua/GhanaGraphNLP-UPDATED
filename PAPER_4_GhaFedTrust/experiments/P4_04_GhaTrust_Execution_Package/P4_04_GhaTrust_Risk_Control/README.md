# GhaTrust Paper 4 — P4_04

Cross-outer-fold, group-aware *exploratory* risk-control study. No model training, no CUDA needed.

## Input

Copy `crossfit_query_confidence.csv` from the P4_03 full result folder into `inputs/`.

## Windows PowerShell

In the directory containing RUN_SMOKE.ps1:

```powershell
python -m pip install -r requirements.txt
.\RUN_SMOKE.ps1
.\RUN_FULL.ps1
```

Or run directly: `python scripts/run_p4_04.py --evidence inputs/crossfit_query_confidence.csv --output outputs/p4_04_full`.

## Output

- `fold_risk_control.csv`: per fold/method/task/risk thresholds and held-out coverage, query risk, accepted-group any-error risk, cluster bootstrap interval
- `split_integrity.csv`: calibration/evaluation disjoint-group audit
- `task_policy_summary.csv`: across-fold task summaries
- `macro_policy_summary.csv`: equal-task macro summaries
- `P4_04_REPORT.md`, `RUN_STATUS.json`

## Interpretation

Threshold selection uses two folds, evaluation uses the remaining fold. Calibration counts **groups with any accepted error** among groups where at least one query was accepted. A Bonferroni-corrected Clopper–Pearson bound is used as a *development screening rule*, not as a certified guarantee of deployment risk. It needs independent, exchangeable group-level observations and stable score distributions. The original architecture was already explored on this dataset; this is not an untouched confirmatory test. Abstain-all yields no measurable conditional error, not zero error. Review per-task performance; a macro average can hide failure for a particular language or direction.
