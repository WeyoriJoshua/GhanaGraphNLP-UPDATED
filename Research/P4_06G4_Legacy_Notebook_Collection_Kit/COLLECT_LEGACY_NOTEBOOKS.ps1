param(
    [string]$Root = "C:\Users\Admin\OneDrive\Desktop\PhD"
)
$ErrorActionPreference = "Stop"
$Expected = [ordered]@{
    "Paper1_FINAL_CLEAN_Publication_Pipeline.ipynb" = "e307f0fc87c782d917049d3b0c998e446d5a948f74e35c0c2a28fc4749294b6c"
    "Paper1_FINAL_Publication_Ready_Pipeline.ipynb" = "228c623bd5154c53dcd30810b3c3131bcfc0e673ed3cda9da8d7d054c10c8da7"
    "Paper1_FINAL_Publication_Ready_Pipeline_COLUMN_FIX.ipynb" = "01fc090ab84bf9103094d26c88541297421dba2a6f3fc99169cc8735fa42bd29"
    "Paper1_FINAL_Publication_Ready_Pipeline_TARGET_LANGUAGE_REPAIR.ipynb" = "beb641b8b209a269f25b58e9010c214431d70836e8924d45510cd8e90ed62a8f"
    "Paper1_Relational_Linguistic_Knowledge_Publication.ipynb" = "0abf1254d25a7245a7c6e9123e65297dfa13b98a47aee15b7e15dbfb8e5cf7e0"
    "Representing_Relational_Linguistic_Knowledge_for_Ghanaian_Languages_A_Graph_Structured_Resource_and_Baseline_Evaluation.ipynb" = "c6400ee170473e310a6030d0aac26457860ceb15dacdab0e314be2e1a21224b6"
}
$Base = Split-Path -Parent $MyInvocation.MyCommand.Path
$OutputDir = Join-Path $Base "outputs"
$StageDir = Join-Path $OutputDir "legacy_notebooks"
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null
$Files = @(Get-ChildItem -LiteralPath $Root -Recurse -File -Filter "*.ipynb" -ErrorAction SilentlyContinue)
$Records = @()
$Counter = 0
foreach ($Name in $Expected.Keys) {
    $Matches = @($Files | Where-Object { $_.Name -eq $Name })
    if ($Matches.Count -eq 0) {
        $Records += [pscustomobject]@{notebook=$Name; expected_sha256=$Expected[$Name]; observed_sha256=""; hash_matches=""; path=""; status="NOT_FOUND"}
        continue
    }
    foreach ($File in $Matches) {
        $Counter++
        $Hash = (Get-FileHash -LiteralPath $File.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        $Match = ($Hash -eq $Expected[$Name])
        $Target = Join-Path $StageDir ("{0:D2}_{1}" -f $Counter, $File.Name)
        Copy-Item -LiteralPath $File.FullName -Destination $Target -Force
        $Records += [pscustomobject]@{notebook=$Name; expected_sha256=$Expected[$Name]; observed_sha256=$Hash; hash_matches=$Match; path=$File.FullName; status=$(if ($Match) {"HASH_MATCH"} else {"FOUND_HASH_DIFFERS"})}
    }
}
$Report = Join-Path $OutputDir "P4_06G4_Legacy_Search_Report.csv"
$Records | Export-Csv -LiteralPath $Report -NoTypeInformation -Encoding UTF8
$Zip = Join-Path $OutputDir "P4_06G4_Legacy_Notebooks.zip"
$Copies = @(Get-ChildItem -LiteralPath $StageDir -File -ErrorAction SilentlyContinue)
if ($Copies.Count -gt 0) {
    Compress-Archive -Path (Join-Path $StageDir "*") -DestinationPath $Zip -Force
    Write-Host "Notebook copies: $($Copies.Count)"
    Write-Host "ZIP: $Zip"
} else { Write-Host "No legacy notebooks located under $Root" }
Write-Host "Search report: $Report"
$Records | Format-Table notebook,status,hash_matches -AutoSize
