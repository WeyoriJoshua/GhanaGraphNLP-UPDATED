param([string]$Device="cuda",[string]$Python="python")
$ErrorActionPreference="Stop"
Push-Location $PSScriptRoot
try {
  & $Python scripts/run_p4_02_confidence.py --train inputs/train.csv --output outputs/p4_02_full_e5 --backend e5 --model intfloat/multilingual-e5-base --device $Device --outer-folds 3 --inner-folds 2 --rewires 5 --bootstrap 1500
  if ($LASTEXITCODE -ne 0) { throw "P4_02 full run failed: inspect outputs/p4_02_full_e5/RUN_STATUS.json" }
} finally { Pop-Location }
