# GhaGraphReliance Paper 2 — E5 Nested Consolidated Pipeline

This is the **full runnable E5 code**, not a claim that the neural experiment has already been executed. It uses training-derived grouped outer folds and separate inner score generation. Original Paper 1 train.csv is bundled under `inputs/`. Other Paper 1 files are unchanged.

## Windows installation

```powershell
cd "C:\Users\Admin\OneDrive\Desktop\PhD\GhaGraphReliance_P2_E5_Consolidated"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
# Install a compatible CUDA-enabled PyTorch from https://pytorch.org/get-started/locally/ if needed.
python -c "import torch; print('CUDA:',torch.cuda.is_available()); print(torch.__version__)"
```

If CUDA is unavailable, run with `--device cpu` (slower). First use the smoke check below.

## One command: all five languages / real pretrained E5

```powershell
python scripts\run_e5_paper2.py --train inputs\train.csv --output outputs\e5_all_five --backend e5 --model intfloat/multilingual-e5-base --device cuda --outer-folds 3 --inner-folds 2 --batch-size 32 --chunk-size 64 --bootstrap 500
```

The pretrained model is downloaded from Hugging Face on first use. If the download fails, verify internet and model access. **Do not share authentication tokens**. The run computes embeddings for source and candidate roles with the model's required `query:` and `passage:` prefixes. These frozen embeddings are cached in memory only and reused across tasks/folds to avoid repeated GPU inference. The retrieval graph is reconstructed separately from allowed training pairs for **each fold**. It never includes the held-out translation links.

## Fast code path smoke check — NOT E5

```powershell
python scripts\run_e5_paper2.py --backend hash-smoke --device cpu --languages Ewe --max-pairs-per-language 45 --outer-folds 2 --inner-folds 2 --bootstrap 25 --output outputs\smoke
```

Smoke outputs MUST NOT be used as research results. They only verify execution. Outputs: `PREFLIGHT.json`, `fold_integrity.csv`, `nested_oof_query_metrics.csv`, `task_metrics.csv`, `language_summary.csv`, `grouped_bootstrap.json`, `resource_phases.csv`, `RUN_STATUS.json`, `EXECUTION_REPORT.md`.

## Methodological limits

- Uses only training pairs and original `overlap_group_id` group partitioning; no Paper 1 candidate-test.
- The small 0.005 fusion weight was informed by older, inspected validation, **so this remains exploratory** even with nested folds; do not call it confirmatory.
- E5 model is frozen; it does **not** need per-fold retraining. Cached fixed pretrained embeddings are permissible because no fold labels enter encoding. Fold-specific retrieval candidates and graph links remain restricted.
- Candidate pools are **fold-specific evaluation translations**, not all original Paper 1 candidate pools. Report this protocol difference.
- Publisher-observed paired translations are relevance labels; independent linguistic review is outstanding.
- The E5-only and graph-aware selectors are fit on inner-fold generated examples. The graph-aware model has more features; this is **not a strictly equal-dimensional capacity match**. Any positive finding requires additional matched-capacity controls.
- Reusing the same English string within different language rows is grouped by original overlap IDs. There may be `group_key` concatenations if a query shares multiple relevance pairs; manual interpretation should account for group dependence.
- The matched statistical uncertainty uses group bootstrap, but does not certify prior experimental selection bias. Final independent heldout data remains necessary.
- Peak memory is process RSS at phase boundaries; no energy/FLOPs/GPU profiler claimed.
- No fabricated or retrospectively inferred experimental metrics are included.
