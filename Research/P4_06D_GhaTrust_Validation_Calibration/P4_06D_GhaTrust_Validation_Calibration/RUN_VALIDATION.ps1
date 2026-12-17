$ErrorActionPreference = 'Stop'
python scripts/run_p4_06d.py --backend e5 --output outputs/p4_06d_full --device cuda --rewires 5 --batch-size 32 --chunk-size 48
if ($LASTEXITCODE -ne 0) { throw 'P4_06D validation E5 failed' }
