# P3_07 Research Protocol: Group-Disjoint Replication of Alignment Evidence and Graph Diffusion

## 1. Research questions and decision scope

RQ1. Does direct use of training-only bilingual lexical alignment evidence improve retrieval over frozen multilingual E5 across three group-disjoint development folds?

RQ2. With **the identical retained bilingual lexical evidence**, does three-cross-edge graph diffusion outperform direct lexical projection after training-only selection of E5 fusion strength?

RQ3. Does the authentic alignment graph retain an advantage over two independently rewired, binary degree-preserving controls when both sides use **the same fusion weight**?

RQ4. Are any benefits consistent across Ewe, Fante, Ga, Kusaal and Twi, both retrieval directions and independently annotated alignments?

**Scope:** this is an operator/feasibility replication, *not* a new GNN, human-confirmed alignment model, or external generalization proof.

## 2. Data and immutable predecessor evidence

The exact previous `inputs/train.csv` is used: 18,561 pairs across five language pairs, SHA-256 `e66315039fe1ff897b4d0869aeb689fd649198cbbe8f69f6081eb5f3b84723e5`. Prior P3_05 and P3_06 snapshots are copied unmodified into `baseline_P3_05/` and `baseline_P3_06/`. File hashes are recorded in the new configuration and historical evidence manifest. Never pool historical P3_05/P3_06 scores with P3_07 paired tests.

The exact 150 P3_06 blind human-review pairs are retained; 30 per language. Their **148 overlap groups** contain **452 corpus records**, all removed before forming P3_07 folds, even if some group members are not shown to reviewers. The remaining 18,109 pairs form the computational pool. This changes the outer fold identities and candidate sets relative to P3_06. It is intentional to prevent use of the annotation sample as training or evaluation material.

## 3. Partitioning and information-flow boundaries

1. Fix 150 review pairs and remove all members of the same overlap groups from computation.
2. Generate three `GroupKFold` outer partitions **on the remaining 18,109 pairs**. All language tasks derive from these same group-disjoint partitions.
3. For each outer fold, split *only outer-training pairs* once using `GroupShuffleSplit(test_size=0.20, random_state=9307 + fold)` into an inner aligner-fit subset and an inner tuning subset.
4. Estimate IBM1-style links on inner fit only; compute inner-validation retrieval for all beta-grid values. The inner set selects one beta per operator, optimizing mean Success@1 equally across five languages and two directions, breaking exact ties towards the smallest beta.
5. Refit the lexical link estimator on the **entire outer-training subset** using fixed alignment hyperparameters. Recompute direct graph, graph diffusion and two rewired matrices. Apply the inner-selected beta to this model **only on outer-evaluation pairs**.
6. Group-disjoint manifests and exact English/target sentence overlap checks are enforced. Frozen E5 embeddings may be precomputed for texts without supervision, but no outer-evaluation relevance labels are used in fitting/tuning.

The selected beta grid is `{0, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.30}`. Only beta is tuned. Changes to graph thresholds, vocabulary size, diffusion length, feature types, test candidate sizes or ranking conventions require a new experiment, not silent reruns.

## 4. Alignment estimator and graph operator

For each language independently, truncate input sentences to the first 12 whitespace tokens, construct token vocabularies up to 2,000 tokens per side with token frequency ≥2, and estimate **directional no-NULL IBM1-style lexical EM** in both directions (5 iterations). A symmetric score for English token `e` and target token `t` is `sqrt(P(t|e)*P(e|t))`. This is an uncalibrated association, *not* a verified translation probability.

Retain links with co-occurrence support ≥2 and symmetric score ≥0.025, and require mutual top-6 association. Let sparse bipartite matrix `W` contain exactly these retained weighted links.

- **Direct:** row-normalized `W`, used to project English term counts into the target vocabulary (or transposed for the other retrieval direction).
- **Graph3:** row-normalized, sparsity-truncated `W W^T W`, with top-12 sparse truncation after multiplication. Deterministic operator; no trainable graph weights.
- **Typed rewired controls:** two independently seeded random bipartite edge switches that preserve binary degrees and the global edge-weight multiset, *not weighted node strengths*. Apply the same diffusion operator to each rewired W.
- **Encoder:** fixed `intfloat/multilingual-e5-base` embeddings, with `query: ` and `passage: ` prefixes and normalized vectors. Frozen E5 is used unchanged across methods within a fold.

For each retrieval task, align evaluation sentences into an N×N candidate set (true partner at same pair index), compute semantic cosine S_E5, lexical projection cosine S_L and fusion `S = S_E5 + beta*S_L`. Rank by descending score, with deterministic lower candidate-index tie-breaking. Both English→target and target→English tasks are evaluated.

## 5. Controls and estimands

Primary methods: `frozen_e5`, `lexical_direct`, `lexical_graph3`, `e5_plus_direct` and `e5_plus_graph3` (last two beta-tuned in inner development). Two rewired graph diffusion variants each have their own trained-data beta, plus **matched-beta rewired controls** using the authentic graph's beta. An equal-beta direct-vs-graph sensitivity method uses the direct method's beta on graph scores. Fixed beta=0.10 direct and graph scores replicate the earlier coefficient convention as secondary checks, *not* a P3_06 candidate-pool reproduction.

**Primary contrasts:** (1) E5+direct minus E5+graph3; (2) E5+direct minus frozen E5. **Structural contrasts:** E5+graph3 minus both independently rewired matched-beta controls. The equal-beta direct-vs-graph and fixed-0.10 differences are prespecified sensitivity analyses.

Do not conflate an advantage over rewired diffusion with an advantage over **direct lexical alignment**: both comparisons are required to justify graph propagation.

## 6. Reporting and statistical analysis

For each (language, direction, method, outer fold): Success@1, MRR and Recall@10. Equal-task macro means average across five language×two direction tasks, with retrieval queries pooled over each task's three nonoverlapping folds. Also report equal-fold macro, per-language and per-direction results, full inner-beta traces and graph coverage/rewiring diagnostics.

Main uncertainty: 600 independent bootstrap draws of *overlap groups*, not individual sentences, pairing query outcomes by pair ID and retrieval direction and recomputing the ten-task macro each draw. Report 95% percentile intervals and n=groups, with no unqualified significance statements. These resamples are **conditional on the trained operators and current development corpus**, not repeated independent data collections.

Manual audit must examine exact sentence duplication, reviewer sample disjointness, stable ranking/tie handling, outputs from all folds, and any case where fusion beta=0 selects pure frozen E5.

## 7. Human linguistic validation (independent)

Use exactly the **P3_06 150 blinded review sentences**, with two independently qualified reviewers per language (300 annotations). Each assigns zero-based English–target **sure** and **possible** links using the frozen first-12-token convention and provides notes for missing morphology, segmentation, multiword expressions and disagreements. Predictions are stored in separate files and not shared with annotators until labels are frozen.

The evaluator calculates reviewer-level alignment precision (against possible links), recall (against sure links), AER and pair-level sure-link Jaccard agreement. AER with empty sure sets and conflicts require explicit adjudication. Aggregate micro AER from adjudicated sure/possible annotations, report confidence intervals where defensible, and log reviewer qualifications/consent. The program **does not fabricate reviewer labels** or silently mark a partial review complete.

## 8. Prespecified evidence gates and negative-results plan

These are **study-specific operational gates, not universal statistical validity thresholds**:

- Evidence quality: two qualified reviewers per pair; report agreement and adjudicate; investigate all languages with poor alignment quality. Illustrative minimum for proceeding to a new graph learner: adjudicated precision ≥0.70, AER ≤0.35, sure-link agreement/Jaccard ≥0.60 (failure means re-evaluate graph hypotheses, not edit labels).
- Computational direct alignment: positive direct-vs-E5 development effect across at least two outer folds and supported by paired bootstrap, with linguistic validation to follow.
- **Incremental graph value:** positive graph-vs-direct effect in at least two folds, pooled effect ≥+0.5 percentage points, conditional grouped-bootstrap 95% lower bound above zero, and graph outperforming **both** rewired matched-beta controls. All five languages/directions must be disclosed including any substantial regressions.
- If graph fails: **do not** modify the graph repeatedly to obtain a winning score. Preserve negative results and position Paper 3 around the value of bilingual lexical evidence and limitations of graph propagation.
- None of these gates authorizes test-set superiority claims until independent human validation and an appropriately protected external test are complete.

## 9. Reproducibility and limitations

Each fold creates fit/tune/eval group manifests, inner-grid score table, selected beta table, actual retained alignment edges, graph rewiring diagnostics, model-independent query metrics, completion-marker artifact SHA-256 hashes and rerunnable final aggregated tables. Frozen baselines have their own stored hashes. Encoded text cache is separate from output artifacts.

Primary limitations: only one dataset, weak whitespace tokenization, no NULL alignments, uncalibrated edges, single inner split rather than repeated nested model-selection CV, degree but not weighted-strength rewiring, development-only resampled uncertainty, no annotation until actually conducted, and absence of trainable GNN or independently sourced protected evaluation.

## 10. Interpretation of possible outcomes

A direct-lexical win across folds would justify an alignment-augmented retriever investigation **without** asserting graph learning works. A graph-vs-rewired win paired with a graph-vs-direct loss would indicate topology contains useful association but diffusion still underuses it. A robust graph-vs-direct positive effect with review validation could justify designing a separately prespecified trainable alignment-aware GNN, again with an identical-information non-graph control. A failure of both methods to replicate should be reported as nonreplication rather than tuned away.
