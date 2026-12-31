$ErrorActionPreference='Stop'
python scripts/run_p4_05.py --confidence inputs/crossfit_query_confidence.csv --policies inputs/fold_risk_control.csv --output outputs/p4_05_smoke --methods text,aligned_direct_char --max-tasks 2 --bootstrap 10 --noise-reps 2
if ($LASTEXITCODE -ne 0) { throw 'P4_05 smoke test failed' }
