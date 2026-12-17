param([string]$Python="python")
$ErrorActionPreference="Stop"
Push-Location $PSScriptRoot
try {
  & $Python "scripts/run_p3_07.py" --train "inputs/train.csv" --review "review/P3_06_150_BLIND_review.csv" `
     --p3-05-dir "baseline_P3_05" --p3-06-dir "baseline_P3_06" `
     --backend hash --device cpu --smoke-pairs-per-lang 75 `
     --output "outputs/sensitivity_smoke_24tokens" --cache-dir "outputs/sensitivity_smoke_cache" `
     --max-tokens 24 --bootstrap 50
  if ($LASTEXITCODE -ne 0) { throw "P3 sensitivity smoke failed" }
} finally { Pop-Location }
