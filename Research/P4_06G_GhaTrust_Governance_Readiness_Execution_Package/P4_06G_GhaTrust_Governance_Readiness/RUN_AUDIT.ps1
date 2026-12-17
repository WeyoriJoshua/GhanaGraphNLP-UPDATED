$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
python scripts/run_governance_audit.py --inputs inputs --output outputs/p4_06g_governance
if ($LASTEXITCODE -ne 0) { throw 'P4_06G governance audit failed integrity checks. No test access authorized.' }
