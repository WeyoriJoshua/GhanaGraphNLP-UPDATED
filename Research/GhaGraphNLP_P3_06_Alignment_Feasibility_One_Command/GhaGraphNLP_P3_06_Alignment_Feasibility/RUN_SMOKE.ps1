$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
  python -m unittest discover -s tests -v
  if ($LASTEXITCODE -ne 0) { throw 'Unit tests failed' }
  python scripts\run_p3_06.py `
    --train inputs\train.csv `
    --baseline-dir baseline_P3_05 `
    --output outputs\p3_06_smoke_final `
    --cache-dir outputs\p3_06_smoke_cache `
    --backend hash `
    --device cpu `
    --max-pairs-per-language 120 `
    --review-per-lang 4 `
    --ibm-iters 2 `
    --min-support 1 `
    --min-link-score 0.0 `
    --max-vocab 150 `
    --bootstrap 50 `
    --eval-folds 1
  if ($LASTEXITCODE -ne 0) { throw 'P3_06 smoke failed' }
} finally { Pop-Location }
