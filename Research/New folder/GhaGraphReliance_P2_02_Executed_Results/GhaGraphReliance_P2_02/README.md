# GhaGraphReliance P2_02 — Candidate-Level Complementarity and Fixed Reranking

## Purpose
Exploratory audit on previously inspected Paper 1 validation only. Loads original archived E5 and graph-path score matrices, verifies SHA-256 manifests and revised relevance labels, and evaluates fixed rank-percentile fusion, E5 top-k restricted reranking, and observed-relevance oracle top-k ceilings. No models are trained. The candidate-test partition is never read.

## Run on Windows PowerShell
From the folder containing `p2_02_reranking.py`:

```powershell
python -m pip install numpy pandas
python .\p2_02_reranking.py `
  --bundle "C:\Users\Admin\OneDrive\Desktop\PhD\GhaGraphNLP_Verification_Bundle.zip" `
  --splits "C:\Users\Admin\OneDrive\Desktop\PhD\GhaGraphNLP_Final_Split_Evidence.zip" `
  --out ".\results"
```

Both source ZIPs are required. Change their paths if yours differ.

## Output files
- `results/summary.json`: verification and descriptive best-seen configuration
- `results/task_results.csv`: all task-level scores for each fixed fusion condition
- `results/macro_results.csv`: equally weighted ten-task macro results
- `results/candidate_complementarity.csv`: E5 candidate recall, graph selection within E5 top-k, oracle rescue
- `results/query_level_candidate_analysis.csv`: outcomes per query and k
- `results/input_score_checks.csv`: expected baseline and score sanity checks

## Interpretation constraints
The alpha sweep and choice of the highest observed model use the **same** previously inspected validation set. They cannot be described as a generalization improvement, held-out model selection, or confirmatory evaluation. Percentile-rank fusion is a diagnostic: a small weight can produce nontrivial rank changes when candidate pools are large. A capacity-matched text-only learned baseline, separate grouped inner-fold model selection and protected independent evaluation are required before claiming improvement.
