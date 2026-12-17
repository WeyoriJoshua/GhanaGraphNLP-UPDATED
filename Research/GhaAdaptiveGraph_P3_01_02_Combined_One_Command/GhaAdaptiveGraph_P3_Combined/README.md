# GhaAdaptiveGraph — Combined P3_01 / P3_02 Development Runner

## Scientific scope and status

This is a **single-launch, resumable development experiment**, not a protected final-test protocol. It uses the same 18,561-row `train.csv` as GhaGraphNLP Papers 1–2. The input file hash is recorded automatically. The main launch creates **three GroupKFold outer folds**, with overlap groups never split across train/evaluation partitions. A two-fold inner split is **integrity checked** but **is not used to tune GNN hyperparameters**. Those hyperparameters are prespecified in the command. Do not describe the experiment as nested hyperparameter optimization.

**Core design:** We learn an **inductive token co-occurrence graph**, derived solely from each outer training fold. Token nodes are language scoped (English or one of Ewe/Fante/Ga/Kusaal/Twi). Directed typed edges connect short-range within-language co-occurrence and cross-language *paired-sentence token co-occurrence*. Cross-language edges are **not verified word alignments**. This graph is *not identical to the original Paper 1 heterogeneous sentence–token resource*. Inference on unseen sentences pools training-vocabulary token representations; evaluation translation links and evaluation nodes never enter the fitted graph. Report this representation difference whenever comparing Paper 1/2.

**Fitted models:** `text` (learned token adapter without graph propagation); `sage` (mean-neighbor GraphSAGE-style propagation); `rgcn` (relation-type-specific propagation); `gated_rgcn` (the same relation-aware propagation plus a learned per-sentence gate). These are lightweight proof-of-concept designs implemented in vanilla PyTorch and **not a claim to reproduce every architectural detail of external GNN packages**.

**Baseline models:** frozen multilingual E5; training-fitted character TF-IDF; fixed score fusion `E5 + 0.03 × character-TFIDF`; independent training-only IBM Model 1-style token translation estimator (`--em-iters 20`). **The latter is not claimed identical to Paper 1's full lexical EM20 pipeline**; the normalization and sentence scoring here are explicitly implemented in `run_paper3.py`.

## 1. Prerequisites

Windows PowerShell, Python 3.11, the verified NVIDIA RTX 3060 GPU, and a working CUDA-enabled PyTorch installation. From this folder:

```powershell
python -m pip install -r requirements.txt
python -c "import torch; print('CUDA available:',torch.cuda.is_available()); print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
```

If CUDA is `False`, restore your working CUDA PyTorch setup before running `--device cuda`. Do not install a CPU-only torch wheel over the working CUDA build. `sentence-transformers` will download `intfloat/multilingual-e5-base` through Hugging Face unless already cached.

## 2. ONE COMMAND: complete five-language development experiment

```powershell
python scripts\run_paper3.py `
    --train inputs\train.csv `
    --output outputs\five_language_e5 `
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
    --em-iters 20 `
    --bootstrap 300
```

This run trains four independent neural conditions per fold, evaluates the frozen E5 reference and three non-neural lexical conditions, and writes all tracked outputs. On a 6 GB GPU, if CUDA reports out-of-memory, rerun under a **new output folder** using `--batch-size 48 --width 32 --encoder-batch 12`; those are scientifically different model settings. Do not mix results in one output directory. The runner fails on a CUDA mismatch rather than silently switching to CPU.

## 3. Optional quick software check (not a research experiment)

```powershell
python scripts\run_paper3.py `
    --train inputs\train.csv `
    --output outputs\local_smoke `
    --backend hash --device cpu `
    --languages Ewe `
    --max-pairs-per-language 40 `
    --outer-folds 2 --inner-folds 2 `
    --epochs 1 --batch-size 16 `
    --width 16 --max-vocab 150 `
    --em-iters 2 --bootstrap 20
```

The default command is the pretrained-E5 experiment; `--backend hash` is solely for validating code without model downloads. Never combine hash and E5 results in the same scientific table.

## 4. What the runner writes

- `CONFIG.json`, `RUN_STATUS.json`: recorded inputs, execution scope, results and caveats.
- `outer_00`, `outer_01`, `outer_02`: each outer fold's models (`.pt`), graph statistics, training curves, inner-split checks, task and query metrics, model-specific resource phases and completion marker.
- `all_task_metrics.csv`, `all_query_metrics.csv`, `paired_bootstrap.csv`: cross-fold results, equal-task macro comparisons and group-resampled uncertainty.

Resume by repeating **the identical command**. Only outer folds with matching input hash + configuration and `COMPLETED.json` are skipped. If a fold fails halfway, it restarts that fold. Do **not** modify the input file, configuration, or output files after completion; use new output directories for changed runs.

## 5. Interpretations and limits

- The available train.csv was earlier used in Paper 1/2 research development. Thus these are **development** comparisons, not independently protected confirmatory claims.
- Candidate pools consist of fold-evaluation sentences for each language/direction. Correct relevance is defined using each row's paired translation. Other valid answers may exist; qualified linguistic review is outstanding.
- Equal-task macro Success@1 values must not be directly compared with Paper 2 results obtained with different candidate pools and protocols.
- GraphSAGE and R-GCN models use a *token graph of paired-sentence co-occurrence*. The experiment tests a learning mechanism and does not prove that original Paper 1 graph storage confers an advantage.
- The four neural models use fixed declared hyperparameters and are not guaranteed parameter-count matched. An additional capacity-matching/seed study is needed for strong architecture-specific attribution.
- Fixed `E5 + 0.03 × TF-IDF` fusion is a prior exploratory comparison coefficient, not an optimal weight selected on unseen data. Do not present it as a tuned optimum.
- The lexical EM uses truncated whitespace token sequences and independently fitted directional alignment probabilities; its result cannot be equated to Paper 1 EM20 absent an implementation equivalence audit.
- The group-bootstrap accounts for shared overlap groups across tasks, but cannot remove historical model-selection bias or linguistic ambiguity.

## 6. Upload for independent audit

After the complete run, ZIP `outputs\five_language_e5` and upload it. The model checkpoints can make the ZIP large; at minimum provide `RUN_STATUS.json`, `CONFIG.json`, `all_task_metrics.csv`, `all_query_metrics.csv`, `paired_bootstrap.csv`, `outer_*/graph_stats.json`, `outer_*/inner_integrity.csv`, `outer_*/resource_phases.csv`, `outer_*/*_training.csv`, and `outer_*/COMPLETED.json`.

Original project files are read-only. **The included source sentence pairs may be subject to GhanaNLP data licensing. Do not publish or redistribute this ZIP publicly until source-rights and derivative redistribution permissions have been verified.**
