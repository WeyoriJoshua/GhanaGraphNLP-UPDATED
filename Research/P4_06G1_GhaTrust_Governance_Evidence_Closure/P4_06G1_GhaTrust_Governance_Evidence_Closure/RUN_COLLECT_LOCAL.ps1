param([string]$PhdRoot = 'C:\Users\Admin\OneDrive\Desktop\PhD')
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
python scripts/collect_local_evidence.py --phd-root $PhdRoot --output outputs/P4_06G1_LOCAL_CANDIDATE_EVIDENCE.csv
if ($LASTEXITCODE -ne 0) { throw 'Local evidence inventory failed' }
