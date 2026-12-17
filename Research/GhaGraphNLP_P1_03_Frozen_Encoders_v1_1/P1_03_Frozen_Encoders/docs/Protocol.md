# P1_03 development protocol — 2 November 2026

Scope: training-graph statistics and validation-only retrieval. Candidate test is never scored. Corpus prior exposure, licence/provenance and language-review limits remain as previously recorded. This is not a frozen publication benchmark. No encoder fine-tuning or graph model fitting occurs.

## Lineage
The complete included split and graph reference runs are checksum-verified. The graph must point to the supplied split gate. The user has separately reproduced these graph/split counts and split-manifest checksum on Windows. Full graph artifacts were supplied in the generated package, not newly uploaded by the user; this execution uses the reference copies. Older stages are not overwritten. Every new result folder carries its configuration, code and input-gate hashes.

## Character baseline
Fit a shared character 3–5-gram TF-IDF vocabulary and IDF on unique training sentences from English and all five local languages. This is statistical fitting on training text only, not encoder/graph training. No validation text is used to fit vocabulary, IDF or feature selection. Use min_df=2, maximum 200,000 features, sublinear TF, L2 normalization and lowercase=False. Case and orthographic characters are retained. Shared orthography, names and numbers can help this baseline; it does not establish semantic translation ability.

## Frozen encoders
Implemented: sentence-transformers/LaBSE and sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2. Disabled in the lightweight default configuration. Enabled models must either use an explicitly provided local checkpoint or explicitly permitted download. Online runs resolve and record the immutable repository commit before loading. Local runs hash every checkpoint file. There is no silent fallback or substituted encoder. Model parameters have requires_grad=False and eval mode; encode returns normalized embeddings. Cosine similarity is their dot product. Maximum sequence lengths are fixed in config; truncation counts are exported. GPU can be selected automatically by Sentence Transformers; actual device is recorded. Downloads/dependencies must be available on the user's machine; this notebook never installs or changes core packages.

These two encoders supply initial neural references, not an exhaustive current state-of-the-art comparison. Later baseline selection must be justified against language coverage, closest work and computational budgets. No neural results are claimed until a successful enabled run.

## Retrieval and metric definitions
Evaluate all unique validation queries against the full validation candidate pool independently for each language and direction. No sampled candidate pools. Observed positives come from source pairs; non-observed pairs may contain unannotated translations. Punctuation variants are not automatically accepted as additional positives. Candidate IDs define deterministic ascending tie order.

Success@k is 1 if any observed positive occurs in the first k positions. Recall@10 is the fraction of all observed positives in the first 10. MRR uses the first observed positive. nDCG@10 uses binary observed relevance and ideal ranking over all known positives, capped at 10. Full score matrices with ordered query/candidate IDs, top-10 predictions and per-query metrics are retained. Input text is recoverable through split manifest and content-based IDs.

Random baseline is an exact mathematical expectation over uniform candidate permutations conditional on candidate and positive counts. It is not a fabricated prediction or a sampled run. For m positives among N candidates: P(hit@k)=1-C(N-m,k)/C(N,k), expected recall@k=min(k,N)/N, expected DCG is (m/N) times the discount sum. Expected reciprocal rank uses the minimum-positive-rank distribution; small exhaustive-permutation tests verify the implementation.

Task means are query-weighted within language/direction; final macro average weights five languages and two directions equally. Task confidence intervals use 1,000 overlap-group bootstrap replicates, preserving query multiplicity within each sampled group. These intervals condition on the fixed corpus, fixed encoder and observed relevance; they are not training-seed or annotation-quality uncertainty. No macro confidence interval or significance test is claimed in this stage. No tuning/selection against candidate test.

## Graph statistics
Count typed directed edges, node types, weak components, isolated nodes, degree counts and self-loops from the existing training graph. The undirected degree counts unique neighbors and is not a weighted directed degree. Language hubs strongly affect weak connectivity. CSV degree distributions are provided; expensive path/clustering metrics are not approximated or invented. No claim of efficiency is drawn from these counts.

## Sources consulted
- https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
- https://huggingface.co/sentence-transformers/LaBSE
- https://sbert.net/docs/package_reference/sentence_transformer/model.html
Consulted 2 November 2026. Official implementation/model documentation informed the APIs; this is not a literature novelty review.
