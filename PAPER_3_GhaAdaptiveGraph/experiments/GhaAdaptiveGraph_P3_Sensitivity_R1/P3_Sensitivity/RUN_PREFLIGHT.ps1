# Runs quick dataset, historical provenance, review holdout and fold-integrity checks.
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
  $env:PYTHONHASHSEED = '0'
  & python scripts\preflight_p3_07.py
  if ($LASTEXITCODE -ne 0) { throw "P3_07 preflight failed with Python code $LASTEXITCODE" }
} finally { Pop-Location }
