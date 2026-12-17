param([string]$Python="python")
$ErrorActionPreference="Stop"
Push-Location $PSScriptRoot
try {
  & $Python scripts/run_p4_02_confidence.py --train inputs/train.csv --output outputs/p4_02_smoke --backend hash-smoke --outer-folds 3 --inner-folds 2 --rewires 1 --bootstrap 20 --max-pairs-per-language 60 --graph-alphas 0,0.01 --lexical-betas 0,0.01
  if ($LASTEXITCODE -ne 0) { throw "P4_02 smoke test failed" }
} finally { Pop-Location }
