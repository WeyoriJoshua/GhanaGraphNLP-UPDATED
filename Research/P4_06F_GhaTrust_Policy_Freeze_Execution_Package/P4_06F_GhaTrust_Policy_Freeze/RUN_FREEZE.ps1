$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
  python scripts/freeze_policy.py --inputs inputs --output outputs/p4_06f_freeze
  if ($LASTEXITCODE -ne 0) { throw 'P4_06F freeze audit failed' }
} finally { Pop-Location }
