$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
python scripts/run_active_permutation.py --backend e5 --device cuda --output outputs/active_permutation_e5
if ($LASTEXITCODE -ne 0) { throw 'Active E5 permutation diagnostic failed' }
