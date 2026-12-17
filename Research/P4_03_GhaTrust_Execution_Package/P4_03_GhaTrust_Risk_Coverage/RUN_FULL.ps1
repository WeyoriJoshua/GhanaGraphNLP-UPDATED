$ErrorActionPreference = 'Stop'
python scripts/run_p4_03.py --evidence inputs/P4_02_confidence_evidence.csv --output outputs/p4_03_full --bootstrap 200 --export-query
if ($LASTEXITCODE -ne 0) { throw 'P4_03 full analysis failed' }
