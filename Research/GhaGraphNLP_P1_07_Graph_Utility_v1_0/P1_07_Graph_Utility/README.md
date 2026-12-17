# P1_07 Graph utility and topology controls

Extract the whole package into a new folder. Open notebooks/P1_07_Graph_Utility_and_Topology_Controls.ipynb, select your existing environment and Run All. Inputs are bundled; do not edit Windows paths. The notebook never installs or upgrades packages automatically. Install missing packages from requirements.txt only in your selected environment if needed.

This is a parameter-free training-graph path retriever, not a GNN. Query token mass propagates through training source incidence, training translation adjacency and training target incidence, then matches candidate counts. Row normalization defines the declared propagation; final matching uses L2-normalized vectors. Original whitespace tokens retain case and punctuation. Source containment is explicitly traversed in reverse; local-to-English scoring also reverses training translation direction. These scoring traversals do not change the stored directed graph specification.

All held-out alignment links are reserved for evaluation. Validation queries and candidates use their own text and training vocabularies only. Their sentence text is checked against training in the notebook. Full validation candidate pools and stable candidate-ID tie breaking match the baseline workload.

Controls: shared-word cosine; removal of translation or containment (degenerate zero-score ablations); three binary translation-edge double-swap controls with preserved source out-degree and target in-degree. Non-translation edges stay fixed. Original with-hub and without-hub connectivity and three rewired without-hub views are exported. Community detection and randomization of all relation types are not implemented or claimed.

Inputs: four split files are verified against the baseline-linked split gate. The two consumed baseline files are verified against their original baseline gate. Other baseline artifacts are not bundled or reverified by this stage. Existing frozen baseline results are imported without re-running models. The code saves 70 score matrices by default, query and task metrics, top-ten predictions for the two substantive new retrievers, zero-score diagnostics, rewiring diagnostics, topology comparisons, paired statistics, a protocol report, resource reports and an output checksum gate.

Paired comparisons are graph_paths minus character TF-IDF, LaBSE, shared-word cosine and the query-wise mean metrics of three rewired graphs. Success@1 and MRR form one eight-test Holm family. Shared global-source-group resampling retains task dependence. The three fixed rewiring seeds are controls, not neural training seeds. These are exploratory development results, not untouched test evidence.

Resource logging is integrated into the same run. CPU timing and sampled process RAM are measured for graph construction, rewiring, scoring, evaluation, statistics and export. Warm task scoring uses one warmup and three timed repeats. No GPU inference is required. Energy and FLOPs are unavailable. Resource files survive failures, but a successful stage gate is created only after completion.

reference_outputs contains a completed run on the analysis host, not your laptop. Local results go under outputs/P1_07_.... ZIP that new run folder for checking. Tests: python -m unittest discover -s tests.

This stage addresses direct graph evaluation and selected topology controls. It does not resolve independent linguistic review, repository release, source permissions, full novelty positioning, semantic/template leakage, a further retrieval encoder or masking experiments. No favourable graph result is assumed.
