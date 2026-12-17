# P3_07 Scientific Change Report and Baseline Preservation

## Historical evidence — left untouched

- P3_05: three-seed original, typed rewiring, cross-lingual removal and no-edge controls. Historical capacity-matched MLP mean Success@1 50.8742%; the previous GNNs did not establish topology-specific value.
- P3_06: one-fold alignment feasibility. Historical E5+direct ≈57.79% and E5+graph diffusion ≈55.19%; direct fusion was stronger. Human validation remained pending.
- P3_07 **does not rewrite either project**. Snapshots of exact P3_05/P3_06 status/config/summary files are included under separate read-only-named folders and checksummed during execution. They are not combined in statistical tests.

## P3_07 changes versus the P3_06 computational pilot

1. The **same** 150 blind review pairs are fixed as a permanent global group-disjoint human-review holdout (452 group-related corpus rows removed) before all three computational folds.
2. All three GroupKFold partitions of the remaining 18,109 corpus records are evaluated, rather than only one fold.
3. Within each outer-training fold, a GroupShuffleSplit selects fusion beta on *inner validation* only, followed by refitting the aligner using the full outer-training fold.
4. Two independently rewired bipartite controls, tuned and **matched-beta** versions, and fixed beta=0.10 sensitivities prevent confounding graph structure with different fusion strengths.
5. No changes in the fixed 12-token cap, 2,000 vocabulary cap, EM iterations, link confidence/degree filters, three-step graph diffusion or frozen multilingual E5 model.
6. Stable rank ties, explicit group and sentence leakage assertions, SHA-256 completion-marker checks, resumable fold outputs and cluster bootstrap across the three nonoverlapping evaluation folds.
7. The co-occurrence vocabulary initialization is explicitly sorted for more deterministic lexical EM across Python processes; the code hash is changed accordingly.

## Primary reporting restriction

Because P3_07 removes review groups globally and changes the candidate sets, P3_06's single-fold pilot results are **not** numerically interchangeable with P3_07 scores. Only matched within-P3_07 controls and paired query outcomes support P3_07 graph-vs-lexical conclusions.

A graph improvement over rewired scores alone does not establish improvement over direct lexical projection. Human review and protected external test remain necessary for confirmatory claims.
