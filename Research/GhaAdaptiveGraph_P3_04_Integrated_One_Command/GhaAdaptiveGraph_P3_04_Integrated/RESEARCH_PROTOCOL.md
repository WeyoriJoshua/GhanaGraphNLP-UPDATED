# P3_04 Prespecified experimental and analysis protocol

## Research objectives

**RQ1: Structural dependence.** Does the original bilingual token co-occurrence graph consistently improve Success@1/MRR/Recall@10 over rewired and edge-free graphs under matched random seeds and evaluation groups?

**RQ2: Adaptive gating utility.** Does evidence-gated relational propagation outperform the ungated R-GCN or GraphSAGE, and are gate activations informative about beneficial/harmful graph additions?

**RQ3: Numerical integrity.** Can the memory-efficient R-GCN operator run without CUDA out-of-memory and preserve the mathematical aggregation computed by the previous implementation?

## Baselines and primary comparisons

- `e5` frozen multilingual E5;
- `text` graph-free trainable adapter;
- `sage` inductive GraphSAGE-style token graph encoder;
- `rgcn` relation-specific GNN;
- `gated_rgcn` learned sentence-level multiplicative message gate;
- Inductive lexical controls and fixed E5/character fusion retained from runner.

Primary contrasts: original-minus-rewired and original-minus-no-edge within model and seed; gated-minus-R-GCN and gated-minus-GraphSAGE on original graph, cross-seed descriptive mean/SD. Secondary post-hoc gate interventions: forcing gate to 0, 1, 0.5 versus learned gate on each trained gated checkpoint. For mechanistic statements, examine gate activation bands and changes to hit@1 relative to E5 and ungated R-GCN. A strong publication claim about gating requires matched **retraining** ablations, not only post-hoc settings.

## Mathematical R-GCN repair

Legacy relation-aware message for edge e of type r_e: `m_e = h[source_e] @ W[r_e]`.

Efficient equivalent: for each relation `r`, compute `T_r = h @ W[r]` once over all nodes, then gather `T_r[source_e]` for edges of that type and scatter-add into destinations. The neighbor-degree average and self transform are unchanged. This avoids the `[E, width, width]` indexed weight expansion. CPU deterministic forward/gradient equivalence tests are bundled; CUDA training results may differ at the last decimal from reduction ordering.

## Data and inference protocol

- 18,561 training pairs in source SHA-256 `e66315039fe1ff897b4d0869aeb689fd649198cbbe8f69f6081eb5f3b84723e5`.
- Three outer GroupKFold partitions, two inner fold-isolation checks (not nested hyperparameter tuning).
- Original, rewired and no-edge configurations on equal held-out candidates.
- Three independently initialized seeds: 20261113, 20261114, 20261115.
- Each fold constructs vocabulary and graph on outer-train pairs only; evaluation translation links are never added.
- A `RUN_REGISTER.csv` records `reused_legacy` versus `fresh` provenance for reproducibility.
- Bootstrap resamples overlap-group IDs **within seed**; across-seed variability is not captured by those intervals and is summarized separately.

## Analysis and decision rule

Positive structural reliance requires a consistently positive original-minus-rewired and original-minus-no-edge effect across at least most seeds and core tasks, with appropriate interval interpretation. If effects remain near zero, conclude the learned model benefits largely from representation capacity, training, or distributional evidence not distinguishable from the tested perturbed structure. Gate novelty is unsupported if gated R-GCN underperforms ungated baselines or gate interventions produce no robust benefit. Preserve all null and negative findings. Do not compare percentages across different candidate-pool protocols as if matched.

## Remaining validity constraints

No protected evaluation, human bilingual judgments, simple-graph exact rewires, larger seed replication, or matched retrained gate controls are claimed. These are potential follow-on requirements depending on the outcomes.
