$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
python scripts/collect_and_audit.py --targets inputs/PRE_SPLIT_EVIDENCE_TARGETS.csv --output outputs
if ($LASTEXITCODE -ne 0) { throw "Collection failed (exit $LASTEXITCODE)" }
