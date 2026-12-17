# P2_03 Protocol — stages and scientific boundary

## P2_03a — executed in this package

1. Verify SHA-256 provenance of E5 and graph candidate-score matrices and revised validation relevance records.
2. Align query IDs, candidate IDs and global English-pivot group IDs. Ten tasks, 4,155 queries, 1,133 groups.
3. Compute original E5 rank-one predictions and two predetermined *for this executable stage* rank-percentile reranking conditions, E5 top 10 with weights 0.005 and 0.020. **These choices were examined in the prior P2_02 validation sweep and are not independent preregistered hyperparameters.**
4. Derive text-only features (top-score, margin, distribution scale, mean, candidate-count) and graph-aware features (graph top-score and margin, candidate coverage, top-10 scores/ranks, agreement). All are label-free inference features.
5. Per setting, fit StandardScaler + Ridge(alpha=10) to predict realized per-query incremental Success@1 ∈ {-1,0,+1}; use five-fold GroupKFold with exact English-pivot group disjointness. Predicted utility >0 activates fixed fusion, otherwise preserve the E5 top prediction.
6. Cross-fit both feature sets, compare unchanged E5, always-on fusion, text-only selector, and graph-aware selector. No fold is used for fitting its own predictions.
7. Report task-equal macro and query-pooled results, activated beneficial/harmful cases and grouped percentile bootstrap uncertainty on the fixed out-of-fold predictions.

**Limitation:** model selection and initial weight exploration previously used the entire validation corpus. P2_03a is diagnostic and not a protected empirical claim.

## P2_03b — required before inferential publication claims

1. Freeze feature lists, model selection rules, thresholds, candidate-pool formation and analysis plan **before** inspecting new evaluation results.
2. Generate nested/grouped out-of-fold *source-training* queries from the 18,561 original training pairs; keep shared English-pivot and language-local normalized groups intact within every split.
3. For each inner fold, reconstruct text-vocabulary and graph incidence/translation operators on only the inner training portion. Exclude held-out translation links and other forbidden information. Generate out-of-fold graph and E5 scores; the pretrained encoder may be frozen, but training-derived retrieval candidate construction must be leakage-safe.
4. Train/select selectors using training-derived OOF rows and perform grouped nested evaluation, separating the outer fold from hyperparameter selection. Do not contaminate outer-fold evaluation with graph edges derived from that fold.
5. Establish a truly protected final set (preferably independently collected and adjudicated), or report results as exploratory only. Paper 1's candidate-test partition currently has freeze status BLOCKED.
6. Obtain independent linguistic judgments and correct incomplete observed relevance sets where admissible; present old and revised result versions separately.
7. Assess group-conditional precision and harm, language-specific effects, calibration and resource cost. Preserve all null findings.
