param(
    [string]$P306Cache = "",
    [string]$Device = "cuda",
    [string]$Python = "python"
)
$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    $base = @(
        "scripts/run_p3_07.py",
        "--train","inputs/train.csv",
        "--review","review/P3_06_150_BLIND_review.csv",
        "--p3-05-dir","baseline_P3_05",
        "--p3-06-dir","baseline_P3_06",
        "--backend","e5",
        "--model","intfloat/multilingual-e5-base",
        "--device",$Device,
        "--cache-dir","outputs/shared_e5_cache",
        "--bootstrap","600"
    )
    if ($P306Cache -ne "") { $base += @("--p3-06-cache",$P306Cache) }
    $variants = @(
      @{ Name="S1_24tokens"; Extra=@("--max-tokens","24","--max-vocab","2000","--diffusion-topk","12") },
      @{ Name="S2_4000vocab"; Extra=@("--max-tokens","12","--max-vocab","4000","--diffusion-topk","12") },
      @{ Name="S3_24neighbors"; Extra=@("--max-tokens","12","--max-vocab","2000","--diffusion-topk","24") }
    )
    foreach ($variant in $variants) {
        Write-Host "Running P3 sensitivity $($variant.Name)" -ForegroundColor Cyan
        $argv = @($base + @("--output","outputs/$($variant.Name)") + $variant.Extra)
        & $Python @argv
        if ($LASTEXITCODE -ne 0) { throw "$($variant.Name) failed. Inspect outputs/$($variant.Name)/FINAL_STATUS.json" }
    }
    Write-Host "All sensitivity variants have completed (development-only)." -ForegroundColor Green
} finally { Pop-Location }
