$ErrorActionPreference = 'Stop'
python scripts/run_p4_04.py --evidence inputs/crossfit_query_confidence.csv --output outputs/p4_04_full --thresholds 40 --bootstrap 100
if ($LASTEXITCODE -ne 0) { throw 'P4_04 full run failed' }
