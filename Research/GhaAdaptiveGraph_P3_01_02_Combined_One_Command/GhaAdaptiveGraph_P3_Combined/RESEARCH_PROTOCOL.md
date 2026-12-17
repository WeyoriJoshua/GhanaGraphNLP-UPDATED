# P3 consolidated research protocol (executed code vs proposed analysis)

## Research hypothesis

When restricted to training-derived bilingual token graphs, a relation-aware message-passing encoder with query-adaptive evidence gating may improve bilingual retrieval over its own graph-free token-adapter reference and over standard GNN propagation. This is **a hypothesis**, not an observed performance gain.

## Questions

- **RQ1**: Do token-graph edges provide an incremental retrieval signal over frozen E5 and a graph-free trainable token adapter?
- **RQ2**: Does relation-specific propagation exceed homogeneous GraphSAGE-style propagation under the same folds and training objective?
- **RQ3**: Does learned per-sentence evidence gating reduce regressions relative to the ungated relation-aware encoder?
- **RQ4**: Does any improvement survive comparison against a training-fitted lexical estimator and a strong hybrid text baseline?

## Data boundaries

The authoritative input is the training-derived 18,561-pair file, SHA-256 `e66315039fe1ff897b4d0869aeb689fd649198cbbe8f69f6081eb5f3b84723e5`. Train/validation folds are formed by `overlap_group_id` with `GroupKFold`. Graph construction fits only on the **outer training** rows; held-out tokens may be mapped to known training-vocabulary nodes but held-out sentence translation links are never used to build the graph. Distinguish this from the official Paper 1 graph resource with sentence, token and language nodes.

## Architecture and information flow

1. Frozen sentence encoder `intfloat/multilingual-e5-base` supplies role-specific query and passage embeddings.
2. Surface tokens are tagged `en:` or `<language>:`; only outer-training tokens enter the graph vocabulary.
3. Relation codes: 0 English token-window co-occurrence, 1 Ghanaian token-window co-occurrence, 2 source-to-target paired-sentence token co-occurrence, 3 target-to-source paired-sentence token co-occurrence. Relation 2/3 is not a gold token alignment.
4. Trainable lexical token embeddings aggregate by either graph-free pooling, GraphSAGE-style homogeneous propagation, or R-GCN-style relation-specific propagation.
5. The evidence-gated R-GCN variant learns a sigmoid gate from the token-aggregated representation, token coverage and pooled-norm feature.
6. The adapted query or passage embedding is `normalize(e_frozen + sigmoid(alpha) * gate * W * mean_pool(token_embeddings))`, with separate query/passage projection matrices.
7. The training objective is bidirectional batch InfoNCE on training pairs; both English→target and target→English losses are included.
8. Evaluation uses exactly the same outer-fold candidate lists for every model. Success@1, MRR and Recall@10 are computed under row-paired observed relevance; ties are deterministically resolved by candidate order.

## Controls and claims

- Frozen E5: no learning on this corpus.
- Graph-free learned text adapter: trained with the same InfoNCE task, but not parameter-count matched to all GNN variants.
- GraphSAGE: homogeneous adjacency mean aggregation.
- R-GCN: relation-specific adjacency aggregation.
- Gated R-GCN: R-GCN with per-sentence evidence gate.
- Character TF-IDF: outer-training-only lexical fit.
- E5+character TF-IDF: fixed exploratory fusion weight.
- IBM Model 1-style lexical EM: independent outer-training fit; it is not an exact reimplementation of the original P1 EM operator.

The runner calculates development-stage group-bootstrap intervals for each comparison with E5. For claims that gating itself provides an advantage, additionally report paired gated-vs-ungated comparisons, multiple-seed stability, and parameter-count controls (not supplied by the first consolidated run). For the strongest architecture interpretation, perform controlled graph-edge perturbations and a protected prospective evaluation after the initial learning results justify them.

## Definition of completion

`RUN_STATUS.json` must indicate `COMPLETED_DEVELOPMENT`, backend `e5`, all requested outer folds complete, zero shared groups in the integrity files, and consistent query-level counts. Hash-backend smoke-test completion never counts as pretrained-E5 model completion.
