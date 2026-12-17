# P3_03 repair and research protocol

1. The prior P3_01/P3_02 R-GCN fold 3 and gated R-GCN fold 1 contained non-finite weights; their published-looking aggregate rankings must **never** be interpreted as performance.
2. This version fails closed when non-finite loss, gradient, parameters, embeddings, or score matrices occur. It also changes the graph transformation (normalized messages/embeddings) and learning rate; new metrics are **a new estimator configuration**, not a direct rerun of the previous model.
3. Original graph vs `rewired` and `no_edges` is a structural-sensitivity comparison, not proof of causal linguistic reasoning. A text-only adapter is included as a graph-free trainable control.
4. Each fixed seed uses group-disjoint three-fold cross-validation and two inner integrity checks. Candidate pools are fold-specific, so compare **within this protocol only**. Inner folds are not used for hyperparameter selection.
5. Prespecified primary comparison: gated R-GCN vs GraphSAGE and vs R-GCN on the same original graph, using query-paired differences and group bootstrap within seed. Across-seed mean and spread should be reported separately; do not treat seeds as independent languages or datasets.
6. After successful guarded runs: audit all checkpoints for finite parameters, verify no missing results and compare per-language changes, then consider a full multi-seed ablation or further method revision. Protected external evaluation and independent linguistic judgments remain future requirements.
