# Hashing encoder software smoke test: results are NOT pretrained E5 research evidence.
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
  $env:PYTHONHASHSEED = '0'
  & python scripts\run_p3_07.py --train inputs\train.csv --review review\P3_06_150_BLIND_review.csv `
      --p3-05-dir baseline_P3_05 --p3-06-dir baseline_P3_06 `
      --output outputs\p3_07_smoke_hash --cache-dir outputs\p3_07_smoke_cache `
      --backend hash --device cpu --smoke-pairs-per-lang 75 --hash-dim 64 `
      --max-vocab 90 --max-tokens 12 --ibm-iters 2 --min-support 1 `
      --min-link-score 0.01 --top-k 5 --diffusion-topk 8 --bootstrap 60
  if ($LASTEXITCODE -ne 0) { throw "P3_07 smoke test failed: exit code $LASTEXITCODE" }
} finally { Pop-Location }
