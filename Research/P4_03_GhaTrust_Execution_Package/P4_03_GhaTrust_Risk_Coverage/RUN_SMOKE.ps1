$ErrorActionPreference = 'Stop'
python scripts/run_p4_03.py --evidence inputs/P4_02_confidence_evidence.csv --output outputs/p4_03_smoke --bootstrap 10 --max-queries 60
if ($LASTEXITCODE -ne 0) { throw 'P4_03 smoke test failed' }
