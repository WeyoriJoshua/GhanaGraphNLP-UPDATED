# Run from an activated Python environment with CUDA-enabled PyTorch.
# This is ONE resumable launch. It does not modify P3_03/P3_04 archives.
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    python scripts\run_p3_05.py `
        --train inputs\train.csv `
        --output outputs\p3_05_full_gatefix_v2 `
        --cache-dir outputs\p3_05_e5_cache `
        --backend e5 `
        --model intfloat/multilingual-e5-base `
        --device cuda `
        --seeds 20261113,20261114,20261115 `
        --controls original,typed_rewired,cross_removed,no_edges `
        --rewire-replicates 2 `
        --outer-folds 3 `
        --inner-folds 2 `
        --models capacity_mlp,sage,rgcn,gated_rgcn,fixedhalf_rgcn `
        --epochs 6 `
        --train-max-batches 16 `
        --batch-size 128 `
        --encoder-batch 32 `
        --max-vocab 6000 `
        --max-tokens 12 `
        --width 64 `
        --lr 0.0003 `
        --bootstrap 300
    if ($LASTEXITCODE -ne 0) { throw "P3_05 failed with Python exit code $LASTEXITCODE. See outputs\p3_05_full_gatefix_v2\FINAL_STATUS.json" }
} finally { Pop-Location }
