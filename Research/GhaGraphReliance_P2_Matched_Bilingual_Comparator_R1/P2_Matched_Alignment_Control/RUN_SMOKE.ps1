param([string]$Python="python")
$ErrorActionPreference="Stop"
Push-Location $PSScriptRoot
try {
 & $Python "scripts/run_p2_matched.py" --train inputs/train.csv --previous inputs/previous_p2_05_query_metrics.csv `
  --output outputs/smoke --backend hash-smoke --device cpu --languages Ewe,Fante `
  --max-pairs-per-language 70 --outer-folds 3 --inner-folds 2 --rewires 2 --bootstrap 40
 if ($LASTEXITCODE -ne 0) { throw "P2 smoke failed" }
} finally { Pop-Location }
