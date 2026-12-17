# P1_REV02C — consolidated validation diagnostic benchmark

This package is an extension of the existing P1_REV_00_01 project. It is NOT a stand-alone virtual environment. Copy `p1_rev02c_benchmark.py` into the existing main project's `scripts/` directory alongside `core.py` and run from the main project root. Do not modify the original datasets or delete previous scores.

```powershell
.\.venv\Scripts\python.exe scripts/p1_rev02c_benchmark.py --self-test
.\.venv\Scripts\python.exe scripts/p1_rev02c_benchmark.py --device cuda --batch-size 8 --allow-blocked-diagnostic
```

Defaults assume the completed `outputs/p1_semantic_audit`, `outputs/p1_rev02a_reconstruction`, `outputs/p1_rev02b_structure` directories and `inputs/train.csv`. Specify paths via `--help` if necessary. The output must be new; use `--output outputs/p1_rev02c_benchmark_v2` after a failed partial run rather than overwriting it. CUDA is mandatory if requested; there is no silent CPU fallback. Existing CUDA PyTorch, sentence-transformers, huggingface_hub, NumPy, SciPy, scikit-learn are required. Models use pinned revisions from the recovered P1_08 config; `--offline` restricts resolution to the local Hugging Face cache. Otherwise missing checkpoints may be downloaded. No model training. Reduce `--batch-size` to 4 or 2 if needed.

## Methods
Ten P1_REV02A score matrices per task are reused after checking all manifest hashes and independently reevaluating all prior query outcomes with the original `core.metrics`. Four additional methods are scored on exactly the same validation candidate inventories: LaBSE (256 tokens), multilingual MiniLM (128 tokens), global training-only character TF-IDF (case-preserving character 3–5 grams, max 200k features, float32, smoothed IDF, raw TF and L2 norm), and case-sensitive whitespace-token count cosine (no fitted statistics). The TF-IDF configuration is a prespecified reconstruction inspired by the historical vocabulary, not proven identical to the historical code. No validation-driven tuning. The neural checkpoints and max lengths match the recorded historical configuration; exact numerical reproduction is not guaranteed across software, normalization and hardware differences. E5 + CSLS is transductive within validation. Graph and flattened scores are retained as equivalence controls, not independent methods. No hybrid selection or external test scoring.

## Outputs
`STATUS.json`, `encoder_manifest.json`, `reuse_checks.csv`, `macro_metrics.csv`, `task_metrics.csv`, `query_metrics.csv`, ten per-task `scores/*.npz` and two `embeddings/*.npz`. Expected: 14 method rows, 140 method-task rows, 58,170 query-method rows, 4,155 distinct validation queries in 1,133 proposed global groups. The new score matrices retain IDs and should be kept locally for blinded dual-relevance sampling. Embeddings contain validation text; do not upload without authorization. Keep previous P1_REV02A matrices and P1_REV02B results unchanged. Upload only the six small summary/metric files named above (excluding matrices/embeddings) for analysis. They contain pseudonymous query IDs, not full corpus text.

The `--self-test` verifies character/token similarity, tie handling and aggregation on synthetic data. Full neural inference and actual data execution are not tested in the authoring environment. This remains a diagnostic-only benchmark with publication readiness false and the leakage gate unresolved; historical candidate test is never scored. Timings and CUDA allocation estimates are descriptive, not standardized efficiency benchmarks.
