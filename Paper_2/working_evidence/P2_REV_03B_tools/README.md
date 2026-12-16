# P2_REV_03B: matched-W operator isolation

Development only. No new E5 encoding. Preserve the original archives and full cache. Run from the project root, with P2_REV_02A_engine and P2_REV_03A outputs intact.

```powershell
python -u P2_REV_03B_tools\operator_isolation.py "New folder.zip" outputs\P2_REV_02B_full --replay outputs\P2_REV_02B_full_replay\REPLAY_STATUS.json --matched outputs\P2_REV_03A_matched_w\MATCHED_W_STATUS.json --output outputs\P2_REV_03B_operator
```

The script refits W from each fitting partition, once per language and split, and reconstructs historical normalized D and Wdiff scores (absolute error <= 1e-5). It constructs T=L1(W) in each direction; U=L1(T T^T T) (unpruned); V=L1(top12(top12(T T^T) T)); H=L2(top12(top12(T T^T) T)) (historical). All use the same lexical cosine and historical per-query min-max score scaling. Direct T has L1 rows. Fixed variants share ED or EDC weights; tuned variants use historical inner-only grid. EU_FIX-ED and EUC_FIX-EDC isolate the specified unpruned transformation with common normalization convention and fixed coefficients. EV_FIX-EU_FIX and EVC_FIX-EUC_FIX measure the combined two-stage pruning effect; EW_FIX-EV_FIX and EWC_FIX-EVC_FIX measure the final row normalization effect under the historical pruned operator. No universal graph necessity or pure causal inference claimed. Optimization is limited to historical grid, group-bootstrap intervals are descriptive pointwise 95% (2000, seed 20261208), no protected evaluation. Historical pruning and normalization steps are tested sequentially, not as a factorial interaction design.

Expected structural checks: 90 inventories, 2358 chunks, 37080 outer queries, 9893 groups, historical and 03A macro error <= 1e-12, all historical and 03A tuned weight choices match, reconstructed anchor score errors <= 1e-5. No expected new performance direction. Completed output is protected against overwrite; use a different folder if deliberately repeating. Partial runs restart from the beginning; full E5 cache remains unchanged. Do not upload the reference smoke report. Upload OPERATOR_STATUS.json, contrasts.csv, operator_diagnostics.csv from the new output folder. Keep query_metrics.csv, task_metrics.csv, inner_weight_selection.csv locally.

Reference smoke report was produced on the existing 692-outer-query hash-smoke cache with explicit --allow-smoke, not E5. Full execution requires the workstation. The operator matrices are recomputed in memory; the script does not persist new candidate-score arrays. Full execution performance not measured.
