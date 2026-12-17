$ErrorActionPreference = 'Stop'
python scripts/run_p4_06d.py --backend hash-smoke --output outputs/p4_06d_smoke --rewires 1 --smoke-train 50 --smoke-validation 12 --device cpu
if ($LASTEXITCODE -ne 0) { throw 'P4_06D smoke failed' }
