# P1_07 reference findings

This is a completed analysis-host validation run. It is not a Windows profiling result or a candidate-test result.

| Method | Macro Success@1 | Macro MRR |
| --- | ---: | ---: |
| graph_paths | 1.57% | 0.0414 |
| rewired_mean | 0.33% | 0.0176 |
| shared_word_cosine | 9.98% | 0.1307 |
| character_tfidf | 24.42% | 0.2769 |
| sentence-transformers/LaBSE | 34.47% | 0.4135 |

Graph minus rewired mean Success@1 is 1.25 percentage points, with pointwise group-bootstrap 95% interval 0.81 to 1.72 points and Holm-adjusted p=0.0016. This supports modest structure-dependent signal for the selected operator, while graph retrieval is substantially weaker than the shared-word control and text baselines. It does not establish strong practical utility, state-of-the-art performance or broad graph benefits.

The original graph remains a single weak component after removing its six language nodes. All three translation-rewired views also remain connected, with the same mean degree. Connectivity is therefore nondiscriminating for these views and must not be presented as evidence of useful linguistic structure. Community structure and other relational tasks remain untested.

The no-translation and no-containment conditions yield zero score for every candidate. Their deterministic tied-ranking outcomes are diagnostic and are not a competitive retrieval result.

Recorded resource observer wall time: 57.25 seconds. Maximum sampled process RAM: 452.28 MiB. Successful phases: 269 of 269. These are analysis-host costs including profiling and exports, not encoder inference latency.

Reviewer progress: direct graph-specific evaluation and selected hub/rewiring checks now have actual evidence, including negative results. Independent linguistic review, public versioned release and permissions, full graph-resource comparisons, another suitable encoder, masking experiments and broader leakage sensitivity remain outstanding. Do not mark the entire major revision resolved.

All 70 saved score matrices were reloaded successfully after export. Input identifier dimensions and finite values were checked. Serialization uses an in-memory buffer and immediate score read-back; eight software tests pass. Repairing the earlier empty export left query metrics, task/macro tables, paired comparisons and topology tables unchanged.
