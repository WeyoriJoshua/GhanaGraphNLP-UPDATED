# GhaGraphNLP P3_06 independent scientific audit

Source archive: `outputs(1).zip` (17 November 2026 upload). No original result files were changed.

## Main conclusion

The one-fold pretrained-E5 computational pilot is complete, but linguistic validation is **not** complete. E5 + direct lexical alignment attains 57.7913% equal-task macro Success@1; E5 + original three-step graph diffusion attains 55.1932%, a -2.5981 percentage-point difference. The original graph exceeds both typed-degree-preserving rewired graph controls, but graph propagation adds no demonstrated incremental benefit beyond direct lexical projection.

## File inventory

- `GhaGraphNLP_P3_06_Independent_Scientific_Audit.docx`: four-page reviewer-style methodological/results audit.
- `integrity_report.json`: checks on archive, partitions, ranks, file checksums, annotations and group overlaps.
- `pilot_method_summary.csv`: independent nine-method ranking.
- `task_level_recomputation.csv`: all 90 task summaries independently reproduced from query records.
- `per_language_method_summary.csv`: five-language macro comparisons.
- `paired_query_changes.csv`: 12,374 matched-query directional changes for the key contrasts.
- `paired_contrasts_recomputation.csv`: exact audit of four supplied bootstrap point estimates.
- `independent_grouped_bootstrap_2500.csv`: independently recomputed conditional group-bootstrap intervals.
- `rewiring_diagnostics.csv`: retained typed bipartite rewiring metadata.
- `linguistic_review_BLIND_150.csv`: *unannotated* original blind reviewer template, no model predictions.
- `audit_p3_06.py` and `rebootstrap_p3_06.py`: standalone Python 3.11 verification source (requires numpy/pandas).

## Reproduce the checks

Place the original ZIP near the scripts, then run:

```powershell
python -m pip install pandas numpy
python audit_p3_06.py ".\outputs(1).zip" ".\audit_recomputed"
python rebootstrap_p3_06.py ".\outputs(1).zip" ".\audit_recomputed"
```

Do not treat grouped-bootstrap intervals as protected-test inferences: they condition on a fixed one-fold pilot, training-derived lexicon, and prespecified fixed hyperparameters (fusion beta = 0.1). The 150 reviewer pairs are selected but unannotated. P3_05 historical file hashes were carried into P3_06, but the P3_05 raw result files were not included in the uploaded ZIP for independent byte-level verification.

## Next step

Complete blinded independent linguistic review first, then decide whether to run a new three-fold, inner-tuned direct-lexical vs diffusion replication. Do not initiate a new GNN solely because graph diffusion beats randomized links; direct lexical alignment is the stronger matched-information comparator.
