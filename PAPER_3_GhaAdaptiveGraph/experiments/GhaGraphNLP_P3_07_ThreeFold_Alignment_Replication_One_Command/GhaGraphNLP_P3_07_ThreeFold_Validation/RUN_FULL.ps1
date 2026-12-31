# P3_07: three group-disjoint folds with training-only nested fusion selection.
# Usage: powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\RUN_FULL.ps1"
# Optional reuse: -P306Cache "C:\path\to\outputs\p3_06_e5_cache"
param([string]$P306Cache = "")
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
  $env:PYTHONHASHSEED = '0'
  # Verify the fixed reviewer holdout and all split boundaries before loading E5.
  & python scripts\preflight_p3_07.py
  if ($LASTEXITCODE -ne 0) { throw 'P3_07 preflight failed; E5 training not started' }
  $arguments = @(
    'scripts\run_p3_07.py',
    '--train','inputs\train.csv',
    '--review','review\P3_06_150_BLIND_review.csv',
    '--p3-05-dir','baseline_P3_05',
    '--p3-06-dir','baseline_P3_06',
    '--output','outputs\p3_07_threefold_e5',
    '--cache-dir','outputs\p3_07_e5_cache',
    '--backend','e5',
    '--model','intfloat/multilingual-e5-base',
    '--device','cuda',
    '--encoder-batch','32',
    '--max-tokens','12',
    '--max-vocab','2000',
    '--ibm-iters','5',
    '--min-support','2',
    '--min-link-score','0.025',
    '--top-k','6',
    '--diffusion-topk','12',
    '--rewire-seed','8118',
    '--inner-fraction','0.20',
    '--inner-seed','9307',
    '--beta-grid','0,0.025,0.05,0.075,0.1,0.125,0.15,0.2,0.3',
    '--bootstrap','600'
  )
  if (-not [string]::IsNullOrWhiteSpace($P306Cache)) {
    $arguments += @('--p3-06-cache',$P306Cache)
  }
  & python @arguments
  if ($LASTEXITCODE -ne 0) { throw "P3_07 failed with exit code $LASTEXITCODE. Inspect outputs\p3_07_threefold_e5\FINAL_STATUS.json" }
} finally { Pop-Location }
