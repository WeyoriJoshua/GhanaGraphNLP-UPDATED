$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
python scripts/paired_group_bootstrap.py --replicates 1000
if ($LASTEXITCODE -ne 0) { throw 'Paired statistics failed' }
