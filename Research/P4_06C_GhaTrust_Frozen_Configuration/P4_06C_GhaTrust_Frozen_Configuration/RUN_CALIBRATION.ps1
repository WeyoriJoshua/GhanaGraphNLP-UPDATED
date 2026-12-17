param([string]$Evidence='inputs/validation_confidence_evidence.csv')
$ErrorActionPreference = 'Stop'
python scripts/p4_06c_calibrate.py --evidence $Evidence --config outputs/p4_06c_freeze/P4_06C_LOCK.json --output outputs/p4_06c_calibration
if ($LASTEXITCODE -ne 0) { throw 'Validation calibration failed; test still BLOCKED' }
