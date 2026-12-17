# GhaGraphReliance P2_03a — Grouped validation cross-fitting (exploratory)

This package executes a **diagnostic cross-fit within Paper 1's previously inspected validation partition**. It is **not yet** the desired training-derived, nested out-of-fold P2_03 experiment. The original bilingual graph remains fixed and was constructed using Paper 1 training records, without validation translation edges. This executable stage assesses whether graph-derived features predict when a *previously explored* fixed reranking perturbation helps a query.

## Files

- `scripts/p2_03_crossfit.py`: validate original score hashes and relevance IDs; produce grouped five-fold out-of-fold selector predictions for two specified fusion weights; benchmark graph-aware vs text-only controls.
- `scripts/p2_03_uncertainty.py`: grouped exploratory percentile bootstrap on saved cross-fitted predictions (2,000 draws). These **do not** correct selection bias or previous validation-data exposure.
- `results/crossfit_summary.csv`: main results.
- `results/fold_integrity.csv`: disjoint groups and fold counts.
- `results/grouped_exploratory_intervals.csv`: descriptive uncertainty estimates.
- `results/oof_predictions_alpha_*.csv`: one out-of-fold prediction per original validation query and setting.
- `results/source_retrieval_checks.csv`, `results/summary.json`: verification and scope.
- `RESEARCH_PROTOCOL.md`, `FINDINGS.md`: controls, limitations, next experimental gate.

## Reproduction on Windows PowerShell

From a directory containing this package and the previously assembled bundles:

```powershell
python -m pip install numpy pandas scipy scikit-learn
python scripts/p2_03_crossfit.py `
  --bundle "C:\Users\Admin\OneDrive\Desktop\PhD\GhaGraphNLP_Verification_Bundle.zip" `
  --splits "C:\Users\Admin\OneDrive\Desktop\PhD\GhaGraphNLP_Final_Split_Evidence.zip" `
  --out results
python scripts/p2_03_uncertainty.py --out results
```

Source ZIPs are referenced as read-only. This package does **not** contain licensed corpora, original source ZIPs, or generated test-set outcomes. The verifier expects archived P1_08 E5 score matrices, P1_07 graph score matrices, revised P1_01 relevance judgments and original E5 query-group metadata.

## Source security and interpretation

- No Paper 1 file is changed.
- No final candidate-test partition is read.
- No trained GNN is claimed.
- All output numbers reflect publisher-observed relevance, without completed independent linguistic validation.
- Five-fold cross-fitting excludes query groups from selector fitting, but the *research programme has previously examined the same validation queries and fusion weights*. Hence these results cannot establish prospective generalization.
