# Independent annotation scoring. Completion requires >=2 actual independent labels/pair.
param([Parameter(Mandatory=$true)][string]$CompletedAnnotations, [int]$Fold=0)
$ErrorActionPreference='Stop'
if ($Fold -lt 0 -or $Fold -gt 2) { throw 'Fold must be 0, 1 or 2' }
$completed = (Resolve-Path $CompletedAnnotations).Path
Push-Location $PSScriptRoot
try {
  $foldName = 'outer_{0:d2}' -f $Fold
  & python scripts\evaluate_linguistic_review.py `
      --review $completed `
      --blind-template 'review\P3_06_150_BLIND_review.csv' `
      --predictions "outputs\p3_07_threefold_e5\$foldName\linguistic_review_predictions_SEPARATE.csv" `
      --output "outputs\p3_07_threefold_e5\human_review_scoring_$foldName" `
      --max-tokens 12
  if ($LASTEXITCODE -ne 0) { throw "Human validation scoring failed with Python code $LASTEXITCODE" }
} finally { Pop-Location }
