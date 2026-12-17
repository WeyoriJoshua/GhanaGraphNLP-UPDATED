$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
python scripts/run_active_permutation.py --backend hash-smoke --device cpu --output outputs/permutation_smoke
if ($LASTEXITCODE -ne 0) { throw 'Active permutation smoke failed' }
