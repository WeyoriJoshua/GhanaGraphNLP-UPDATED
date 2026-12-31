# P2_REV_04A — Expanded historical-scale fusion grid
Development only. Requires previous P2_REV_02A_engine and full verified cache plus P2_REV_03B status. No new E5 inference. Reconstructs U/V from fold-specific fitting records; checks reconstructed D and all 36 historical selections and 36 historical macro metrics. Historical grid [0,.003,.01,.03,.06] is a strict subset of the common expanded grid [0,.003,.01,.03,.06,.10,.20,.40,.80]. All active coefficients use the same grid; two-component systems have 81 configurations, one-component systems 9. Inner success is pooled within each language-direction across its two inner folds, then equally averaged over ten tasks. Ties prefer smaller alpha+beta, then alpha, then beta. Outer metrics do not select weights. Upper-bound choices are reported, not automatically extended. Historical row min-max supplementary scores and raw E5 cosine only; raw cosine and per-query standardization are deferred to 04B. Bootstrap 2000 group draws, pointwise descriptive intervals. No protected confirmation. The U/V scores are not persisted, and incomplete runs restart. Completed output directories are protected against overwrite.

From the existing project root (PowerShell):
```
Expand-Archive -Path .\P2_REV_04A_tools.zip -DestinationPath . -Force
python -u P2_REV_04A_tools\fair_grid.py "New folder.zip" outputs\P2_REV_02B_full --operator outputs\P2_REV_03B_operator\OPERATOR_STATUS.json --output outputs\P2_REV_04A_fair_grid
```
Upload all six output files in outputs/P2_REV_04A_fair_grid: FAIR_GRID_STATUS.json, query_metrics.csv, task_metrics.csv, inner_weight_selection.csv, boundary_audit.csv, contrasts.csv. Do not modify original cache. If a completed output exists, inspect it instead of rerunning.

Smoke tested on 346 pairs, 151 groups, 90 tasks, 692 outer queries; 1380 inner grid records, 36 boundary rows, 19 paired contrasts, historical macro and direct score anchor errors both zero. See reference JSON (not research evidence).
