# GhaAdaptiveGraph — Paper 3 research launch

This package contains an **executed data integrity and grouped split audit** (P3_00) and a detailed **proposed** Paper 3 research blueprint. It does NOT contain a trained GNN or a full P3_01–P3_03 model pipeline. Previous Paper 1/2 files are not modified.

## Run on Windows PowerShell

```powershell
python -m pip install -r requirements.txt
python scripts\p3_00_preflight.py `
  --train "C:\Users\Admin\OneDrive\Desktop\PhD\GhaGraphNLP_P2_E5_Consolidated_One_Command\GhaGraphReliance_P2_E5_Consolidated\inputs\train.csv" `
  --output "outputs\p3_00_local" `
  --outer-folds 3 `
  --inner-folds 2
```

If your train.csv is stored in a different folder, pass its actual location. The SHA-256 printed by the run can be compared to the provided JSON; it should be `e66315039fe1ff897b4d0869aeb689fd649198cbbe8f69f6081eb5f3b84723e5` if the bytes are identical.

## Contents
- `docs/GhaAdaptiveGraph_P3_Research_Blueprint.docx`: research aims, novelty guardrails, mathematical model proposal, comparative baselines, evaluation, ablations, source literature and staged plan.
- `scripts/p3_00_preflight.py`: reproducible read-only input and group-integrity verification.
- `outputs/p3_00/`: actual preflight JSON, fold assignments and integrity tables from this computational environment.
- `requirements.txt`: minimal preflight dependencies.

## Scientific boundary
All new partitions are training-derived and exploratory, not a new untouched final test. The next task is to implement the frozen E5 embedding cache, graph construction and a capacity-matched baseline benchmark under this fold register, then a trainable graph adapter.
