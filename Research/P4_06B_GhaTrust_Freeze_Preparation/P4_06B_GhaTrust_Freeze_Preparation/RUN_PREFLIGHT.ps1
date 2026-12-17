$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
python scripts/p4_06b_preflight.py --inputs inputs --output outputs/p4_06b_preflight
if ($LASTEXITCODE -ne 0) { throw 'P4_06B preflight FAILED; inspect outputs/p4_06b_preflight/P4_06B_PREFLIGHT.json' }
Write-Host 'P4_06B preparation checks passed; candidate-test evaluation remains BLOCKED.'
