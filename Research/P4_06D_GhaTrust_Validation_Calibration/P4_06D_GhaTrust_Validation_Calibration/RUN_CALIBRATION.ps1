$ErrorActionPreference = 'Stop'
python scripts/calibrate_p4_06d.py
if ($LASTEXITCODE -ne 0) { throw 'P4_06D calibration failed' }
