# GhaAdaptiveGraph — P3_03 guarded multi-seed reproducibility package

This package replaces the earlier P3_01/P3_02 runner for **new exploratory executions**. It does not rewrite historical results, and it does not turn the earlier invalid R-GCN/gated-R-GCN runs into valid results.

## Windows setup (PowerShell, activated .venv)

```
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The CUDA check must show `True` for `--device cuda`. Install the CUDA-enabled PyTorch build separately if not.

## One-command guarded replication (three original-graph seeds + one seed for each structural control)

```
python scripts\run_p3_03.py `
  --train inputs\train.csv `
  --output outputs\p3_03_stability `
  --backend e5 `
  --model intfloat/multilingual-e5-base `
  --device cuda `
  --outer-folds 3 `
  --inner-folds 2 `
  --models text,sage,rgcn,gated_rgcn `
  --epochs 6 `
  --train-max-batches 16 `
  --batch-size 128 `
  --encoder-batch 32 `
  --max-vocab 6000 `
  --width 64 `
  --lr 0.0003 `
  --em-iters 20 `
  --bootstrap 300
```

To use all three seeds for every control, append `--control-all-seeds` (significantly more costly). To run only original models, pass `--controls original`. Separate runs live in distinct `control_seedNNN/` subfolders, and folds are resumable only when input and configuration hashes are unchanged. Never redirect these results into the historical `outputs/five_language_e5` directory.

## Structural interventions

- `original`: training-fold bilingual token co-occurrence graph.
- `rewired`: source endpoints permuted within each of the four edge relation types, preserving relation-wise endpoint counts but **not** ensuring simple-graph topology; can create duplicates/self-loops. This is a degree-marginal disruption, not a linguistic causal test.
- `no_edges`: node embeddings trained with zero graph edges. Not identical to a fully graph-free text-only encoder; text-only is a separate control.

## Numerical changes

- R-GCN message aggregation is degree averaged, node vectors are normalized, and relation transforms start at reduced scale.
- Guarded forward loss, gradient, post-step weights, inference embeddings and similarity matrices.
- `clip_grad_norm_` rejects non-finite gradients.
- Failed folds do **not** receive `COMPLETED.json`; orchestration stops immediately and produces `FINAL_STATUS.json` with failure.
- Resume validates exact configuration (including source runner hash). Old, incompatible folders are not silently skipped.

## Results and limits

`RUN_REGISTER.csv`, `per_seed_macro.csv`, `descriptive_summary.csv`, and per-run fold checkpoints, metrics, logs, and paired bootstrap files. Only successful *finite* runs are eligible for analysis. These are **development** estimates: multiple seeds and rewiring are robustness diagnostics, not independent held-out cohorts. The inherited candidate-pool protocol assumes a row-paired positive and misses alternative correct translations. GNN hyperparameters are prespecified, not nested-selected. The alignment-trained EM comparator here is **not** established as equivalent to Paper 1 EM20. The token co-occurrence graph is **not** the original sentence-token heterogeneous graph.

## Quick CPU smoke test (hash features, NOT research results)

```
python scripts\run_p3_03.py --output outputs\smoke_repaired --seeds 42 --controls original --train inputs\train.csv --backend hash --device cpu --max-pairs-per-language 12 --outer-folds 2 --inner-folds 2 --epochs 1 --train-max-batches 1 --batch-size 16 --max-vocab 250 --width 16 --em-iters 0 --bootstrap 0
```
