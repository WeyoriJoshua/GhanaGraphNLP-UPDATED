$ErrorActionPreference = 'Stop'
python scripts/p4_06c_freeze.py --inputs inputs --output outputs/p4_06c_freeze
if ($LASTEXITCODE -ne 0) { throw 'P4_06C freeze failed' }
