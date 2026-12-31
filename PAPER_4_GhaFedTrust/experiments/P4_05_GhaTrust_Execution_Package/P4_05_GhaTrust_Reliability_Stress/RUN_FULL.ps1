$ErrorActionPreference='Stop'
python scripts/run_p4_05.py --confidence inputs/crossfit_query_confidence.csv --policies inputs/fold_risk_control.csv --output outputs/p4_05_full --bootstrap 100 --noise-reps 20
if ($LASTEXITCODE -ne 0) { throw 'P4_05 full run failed' }
