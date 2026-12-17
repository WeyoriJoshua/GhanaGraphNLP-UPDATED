# Separate P3_06 pilot. Optional: -P305Cache "C:\...\outputs\p3_05_e5_cache"
param([string]$P305Cache = "")
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
  $arguments = @(
    'scripts\run_p3_06.py',
    '--train','inputs\train.csv',
    '--baseline-dir','baseline_P3_05',
    '--output','outputs\p3_06_feasibility_e5',
    '--cache-dir','outputs\p3_06_e5_cache',
    '--backend','e5',
    '--model','intfloat/multilingual-e5-base',
    '--device','cuda',
    '--encoder-batch','32',
    '--eval-folds','1',
    '--max-tokens','12',
    '--max-vocab','2000',
    '--ibm-iters','5',
    '--min-support','2',
    '--min-link-score','0.025',
    '--top-k','6',
    '--diffusion-topk','12',
    '--beta','0.10',
    '--rewire-replicates','2',
    '--review-per-lang','30',
    '--bootstrap','300'
  )
  if (-not [string]::IsNullOrWhiteSpace($P305Cache)) {
    $arguments += @('--p3-05-cache',$P305Cache)
  }
  & python @arguments
  if ($LASTEXITCODE -ne 0) { throw 'P3_06 failed. Inspect outputs\p3_06_feasibility_e5\FINAL_STATUS.json' }
} finally { Pop-Location }
