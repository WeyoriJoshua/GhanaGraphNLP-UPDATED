param([string]$Device="cuda",[string]$Python="python")
$ErrorActionPreference="Stop"
Push-Location $PSScriptRoot
try {
  $args = @("scripts/run_p2_matched.py","--train","inputs/train.csv",
    "--previous","inputs/previous_p2_05_query_metrics.csv",
    "--output","outputs/p2_matched_full_e5",
    "--backend","e5","--model","intfloat/multilingual-e5-base",
    "--device",$Device,"--outer-folds","3","--inner-folds","2",
    "--rewires","5","--bootstrap","1500")
  & $Python @args
  if ($LASTEXITCODE -ne 0) { throw "P2 matched comparator failed. Inspect outputs/p2_matched_full_e5/RUN_STATUS.json" }
} finally { Pop-Location }
