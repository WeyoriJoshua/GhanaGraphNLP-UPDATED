# Manuscript reconstruction handoff (diagnostic-only)

## Proposed title
GhaGraphNLP: Graph–Lexical Equivalence, Embedding Geometry and Cross-Corpus Generalisation in Low-Resource Ghanaian Language Retrieval

## Evidence-supported narrative
The internal five-language validation benchmark contains 4,155 directional queries, with publisher-observed relevance. Lexical EM (69.12% macro Success@1) outperforms the factorised binary-IDF graph (40.29%). The graph factorisation and flattened operator have identical recorded ranks and predictions; factorisation requires 81.44% less operator array payload, with slower cached single-query retrieval on the measured CPU. Authentic weighted graph alignment gives 40.29% S@1, compared with 0.314% averaged over 30 rewiring realisations; this supports the importance of the bilingual alignment relation in this operator, not a unique benefit of graph representation. The original internal Ewe/Twi tasks show 76.26% for EM and 47.23% for graph, versus 23.34% and 4.00% on exact-screened FLORES+ Ewe/Akuapem Twi. E5 cosine reaches 87.45%, and transductive E5+CSLS reaches 92.34%. These cross-corpus differences do not isolate domain shift, due to different populations, variety and potential pretraining exposure. All results remain diagnostic pending semantic adjudication.

## Revision map based on original manuscript headings
| Existing section | Proposed revision | Evidence |
|---|---|---|
| Abstract / Introduction / 2.9 Specific research gap and defensible contribution | Replace unconditional leakage-control and graph advantage claims with conditional operator/resource investigation | C01–C09 |
| 3 Data and preprocessing | Keep documented source, splits, counts; add heuristic overlap and concentration analysis; distinguish reviewer templates from completed linguistic review | partition_counts, geometry_internal, overlap_thresholds, annotation_status |
| 4 Graph representation | Explicitly derive factorised-to-flattened identity and isolate normalisation/IDF controls; describe degree-preserving intervention | operator_internal, rewiring_macro, rewiring_diagnostics |
| 5 Evaluation design | Specify ten internal directions, 14 configurations, publisher-observed relevance, deterministic ranking; separate transductive CSLS; describe external cohorts, grouped inference and perturbations | internal_tasks, external_audit, external_contrasts, robustness_macro |
| 6 Results | Replace outdated baseline comparisons with consolidated results, matched controls, efficiency, stress and external reversal. Avoid interpreting old unweighted graph as current weighted operator | internal_macro, internal_contrasts, external_macro, external_gaps_macro, candidate_pool_macro |
| 7 Computational resources and reproducibility | Report hardware, construction phases, array payload and distinct online/cached timing regimes | efficiency_storage, efficiency_latency, efficiency_construction, efficiency_neural |
| 8 Discussion and limitations | Explain conditional alignment utility, equivalence, vocabulary-coverage hypothesis and transfer limitations. State unresolved human judgments | claim_evidence, operator_external, external_geometry |
| 9 Data rights and availability | Do not promise redistribution until permission verified; release eligible code and aggregated artifacts with data access procedure | manifests/external_acquisition.json, artifact_verification |
| 10 Conclusion | Balanced negative and positive results, no general graph superiority | C02–C09 |

## Suggested figure captions
1. Internal retrieval Success@1, macro-averaged over ten directions; publisher-observed relevance; CSLS transductive.
2. Internal versus external Success@1, matched Ewe/Twi directions only; external Twi is Akuapem; externally sourced exact-screened cohort; descriptive comparison.
3. Mean operator array payload and mean task-median cached latency, batch one, full internal candidate inventories; graph and flattened operator have identical recorded retrieval outcomes.
4. Task-macro Success@1 change under four surface perturbations with unchanged publisher-observed relevance. Transformations are not validated as meaning preserving.
5. Mean distinct-pair cosine of training-only E5 representations by language scope; descriptive geometry.
6. Authentic weighted graph versus 30 degree-preserving rewiring realisations, equal-weight directional macro Success@1; not a comparison against other graph architectures.

## Outstanding gates
- Confirm completed independent reviewer judgments for 398 overlap items, 270 below-threshold items and 662 dual-relevance items; validate the actual sampling and adjudication logs before estimating effects.
- Verify local-only matrices, embeddings and raw audit files; byte integrity does not prove model regeneration.
- Confirm redistribution rights for original Ghanaian language corpus; follow FLORES+ access conditions. Nsanku is optional pending permissions.
- Obtain the actual reviewer letter and align each response with the precise comment, location and evidence. The provisional issue matrix is not a submission-ready rebuttal.
- Retain publisher-observed relevance language; no claim of contamination-free held-out test, semantic robustness, universal generalisation, or trained GNN superiority.
