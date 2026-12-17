# P1_03 — graph statistics and validation retrieval

Extract to a NEW directory. Open notebooks/P1_03_Graph_Statistics_and_Development_Baselines.ipynb and run all. Set PROJECT_ROOT if the kernel starts elsewhere. Defaults run character TF-IDF plus analytic random expectation. No GPU required for these. The module uses numpy, scipy and scikit-learn. It never installs packages. Reuse your established Python research environment.

To run frozen LaBSE or multilingual MiniLM, ensure torch, sentence-transformers and huggingface-hub are installed in the chosen environment. In configs/p1_03.json set the relevant encoder enabled=true and either local_path to an existing SentenceTransformer checkpoint, or allow_download=true. An online run records a resolved commit SHA; an offline run hashes checkpoint files. Do not enable downloads without enough network/disk capacity. The authoring environment lacked these neural dependencies, so bundled reports correctly mark both encoders NOT_RUN_DISABLED.

Outputs: baseline_report.json, gate.json, graph_statistics.json, node_degrees.csv, task_metrics.csv, macro_metrics.csv, query_metrics.csv, top10_predictions.csv, tfidf_vocabulary_idf.csv, full task score matrices (.npz), and embeddings/checkpoint metadata for enabled encoders. Each run gets a new artifacts/p1_03/P1_03_* folder. Reports are development results, not candidate-test evaluation. See docs/Protocol.md for metric definitions and limitations.

Reference CPU run: character TF-IDF macro Success@1=0.244738, Success@10=0.326302 and MRR=0.277090; uniform random expected Success@1=0.002709. All 10 language/direction validation tasks were run. No candidate-test ranking or neural weight updates occurred. Four metric tests passed, including exhaustive uniform-ranking comparison for multi-positive random expectations. The engine ran on full data; notebook syntax was checked, but no live Jupyter kernel was available here.

After local execution, share baseline_report.json, task_metrics.csv, macro_metrics.csv and gate.json from the newest folder. To run tests: python -m unittest discover -s tests -v

The package preserves the supplied input artifacts and text. It does not resolve historical test exposure, licence or expert-review limitations, and does not authorize definitive test claims or later model training by itself.
