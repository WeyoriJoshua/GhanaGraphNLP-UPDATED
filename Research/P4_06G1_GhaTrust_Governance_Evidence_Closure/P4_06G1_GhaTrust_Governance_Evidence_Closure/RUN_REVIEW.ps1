$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
python scripts/review_readiness.py --root .
if ($LASTEXITCODE -ne 0) { throw 'Governance readiness validation failed' }
