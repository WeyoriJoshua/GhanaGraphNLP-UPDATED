param([string]$InventoryCsv = ".\P4_Split_Use_Priority_Evidence.csv", [string]$OutputZip = ".\P4_Split_Use_Evidence_Collection.zip")
$ErrorActionPreference = 'Stop'
$items = Import-Csv $InventoryCsv
$tmp = Join-Path $env:TEMP ("P4_split_use_" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tmp | Out-Null
$log = New-Object System.Collections.Generic.List[object]
try {
  $n=0
  foreach($item in $items) {
    $n++
    $name = ('{0:D3}_{1}' -f $n, [IO.Path]::GetFileName($item.path))
    $src = $item.path
    if(-not (Test-Path -LiteralPath $src -PathType Leaf)) { $log.Add([pscustomobject]@{file=$src;status='MISSING';archive_name='';reason=$item.reason});continue }
    $actual=(Get-FileHash -LiteralPath $src -Algorithm SHA256).Hash.ToLowerInvariant()
    if($actual -ne $item.sha256.ToLowerInvariant()) { $log.Add([pscustomobject]@{file=$src;status='CHANGED_HASH';archive_name='';reason=$item.reason});continue }
    Copy-Item -LiteralPath $src -Destination (Join-Path $tmp $name)
    $log.Add([pscustomobject]@{file=$src;status='COPIED';archive_name=$name;reason=$item.reason})
  }
  $log | Export-Csv -Path (Join-Path $tmp 'COLLECTION_LOG.csv') -NoTypeInformation -Encoding UTF8
  $destination=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputZip)
  if(Test-Path -LiteralPath $destination){Remove-Item -LiteralPath $destination}
  Compress-Archive -Path (Join-Path $tmp '*') -DestinationPath $destination -CompressionLevel Optimal
  Write-Host ('Created: '+$destination)
  $log | Group-Object status | ForEach-Object {Write-Host ($_.Name + ': ' + $_.Count)}
  Write-Host 'Upload the resulting ZIP. This collector does not open test-candidate dataset files.'
} finally { Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue }
