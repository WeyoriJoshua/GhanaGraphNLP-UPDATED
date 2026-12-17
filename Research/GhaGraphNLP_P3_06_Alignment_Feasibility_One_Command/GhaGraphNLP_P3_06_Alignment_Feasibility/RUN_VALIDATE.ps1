param(
  [Parameter(Mandatory=$true)][string]$CompletedAnnotations,
  [int]$Fold=0
)
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
  $foldName = 'outer_{0:D2}' -f $Fold
  $root = Join-Path 'outputs\p3_06_feasibility_e5' $foldName
  & python scripts\evaluate_linguistic_review.py `
      --review $CompletedAnnotations `
      --blind-template (Join-Path $root 'linguistic_review_BLIND_template.csv') `
      --predictions (Join-Path $root 'linguistic_review_predictions_SEPARATE.csv') `
      --output (Join-Path $root 'human_alignment_scoring')
  if ($LASTEXITCODE -ne 0) { throw 'Validation scoring failed' }
} finally { Pop-Location }
