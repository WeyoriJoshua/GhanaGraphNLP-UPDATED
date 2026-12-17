# GhaGraphReliance — P2_00/P2_01 research protocol (version 0.1)

## Status and scientific boundary
Completed: exploratory graph–text complementarity analysis using immutable Paper 1 validation score matrices and revised relevance records. Not completed: internal out-of-fold selector training; graph-aware reranking; prospective evaluation; human linguistic annotation.

## Research question
Do the original training-only graph-path scores provide complementary observed-relevance information beyond frozen multilingual E5, LaBSE, and character TF-IDF, and is there sufficient complementarity to justify selective graph use?

## Core pre-registered-in-next-stage definitions
1. E5/Graph binary Success@1 computed by stable descending score order, with input candidate IDs aligned and positive if a top-ranked candidate is among publisher-observed relevant IDs.
2. Graph rescue = Graph success and E5 failure.
3. Potential harm from graph-only substitution = Graph failure and E5 success.
4. Oracle union = E5 success OR Graph success. Uses labels; is a descriptive upper bound for choosing between the TWO top-ranked predictions, **not** a bound for reranking or other fusion strategies.
5. Graph dependence = rank-1 agreement and top-10 candidate set overlap with authentic and rewired graphs. Dependence is not utility.
6. All macro values equally weight the ten language–direction tasks. Query-pooled counts are separately labeled.

## Source data / provenance
- Original score bundles: `GhaGraphNLP_Verification_Bundle.zip`
- Original revised partition and relevance: `GhaGraphNLP_Final_Split_Evidence.zip`, `Revised_Split_Run_1`.
- P1_03: original frozen baseline scores; P1_07: graph and 3 rewiring-score matrices; P1_08: E5 scores.
- Verified identical query/candidate IDs within each of ten tasks are required. 4,155 query rows, 1,133 global groups expected.
- All source ZIPs remain read-only, SHA-256 hashes are captured. No candidate-test partition is opened during this analysis.
- Relevance is publisher-observed, not independently adjudicated; alternate correct translations may be unlabelled.

## Interpretation / design decision
Graph-only complementarity with E5 at rank one is small. Therefore, BEFORE training a utility selector, next examine **candidate-level** potential: the observed-positive rank in E5 and graph, graph success at higher k, and whether the graph can correctly rerank candidates inside a fixed E5 top-k shortlist. Avoid using labels to set decision rules on final evaluation. Assess label-free features and failure modes separately.

## Next stage P2_02 (not yet executed)
- Reconstruct grouped training-only folds from Paper 1 *training* records; eliminate each held-out fold's translation edges from its training graph.
- Produce out-of-fold E5/graph/reranking features with frozen model revision, tokenize and score using a documented input protocol, hold out group components.
- Compare fixed-weight blending, score calibration, lexical alternatives, text-only selector, and graph-assisted selector under matched budgets.
- Set hyperparameters on internal development folds only; separately reserve a protected evaluation dataset or present results as exploratory if none exists.
- Perform group-aware paired statistical tests, per-language analyses and manual error audit if qualified judgments are available.

## Threats to validity
Prior inspection of Paper 1 validation; only publisher-observed relevance; graph-path low baseline performance; model pretraining contamination unknown; scorer input-scale differences; candidate size differs by language; random rewiring mixing not established; no prospective test; no independent linguistic validation. No claim that this project demonstrates a state-of-the-art graph retriever.
