$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    python tests\test_invariants.py
    if ($LASTEXITCODE -ne 0) {throw 'Unit tests failed'}
    python scripts\run_p3_05.py `
        --train inputs\train.csv `
        --output outputs\smoke_local `
        --cache-dir outputs\smoke_cache `
        --backend hash `
        --device cpu `
        --seeds 42 `
        --controls original,typed_rewired,cross_removed,no_edges `
        --rewire-replicates 1 `
        --outer-folds 2 `
        --inner-folds 2 `
        --max-pairs-per-language 12 `
        --epochs 1 `
        --train-max-batches 1 `
        --batch-size 12 `
        --max-vocab 200 `
        --width 16 `
        --bootstrap 20
    if ($LASTEXITCODE -ne 0) {throw 'Smoke test failed'}
} finally { Pop-Location }
