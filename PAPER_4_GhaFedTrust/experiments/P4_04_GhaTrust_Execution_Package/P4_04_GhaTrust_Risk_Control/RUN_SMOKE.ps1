$ErrorActionPreference = 'Stop'
python scripts/run_p4_04.py --evidence inputs/crossfit_query_confidence.csv --output outputs/p4_04_smoke --methods text,aligned_direct_char --thresholds 12 --bootstrap 10
if ($LASTEXITCODE -ne 0) { throw 'P4_04 smoke test failed' }
