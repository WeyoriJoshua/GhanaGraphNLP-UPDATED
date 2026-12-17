# GhaGraphNLP P1_03 v1.2 — resource logging included

Use this package for the next frozen encoder run. Extract to a NEW directory and open notebooks/P1_03_Frozen_Encoders_with_Resource_Logging.ipynb. Select your existing PyTorch environment and Run All. No automatic dependency changes. Requires numpy, scipy, scikit-learn, torch, sentence-transformers and huggingface-hub. psutil is optional; standard-library Windows/Linux RSS fallbacks are included. Model checkpoints download if not cached. Frozen models use CUDA if available, one encoder at a time, with batch size 8. No fine-tuning occurs.

The notebook first performs a separately profiled graph reconstruction, then runs validation baselines with resource logging. Original graph/input outputs remain unchanged. All resources and inputs needed for the run are included except pretrained weights and installed dependencies.

New files: resource_environment.json, resource_phases.csv, resource_benchmarks.json, plus the existing baseline_report.json, task_metrics.csv, macro_metrics.csv, gate.json and resolved_encoder_identities.json. The graph profiling step writes graph_resource_report.json and its own resource files in a separate artifacts/graph_resources folder. Phase/scope definitions and caveats are in docs/Resource_Protocol.md. No energy/FLOPs are claimed.

Shared reporting: upload baseline_report.json, macro_metrics.csv, task_metrics.csv, resource_environment.json, resource_phases.csv, resource_benchmarks.json and gate.json from the newest baseline run. Upload graph_resource_report.json and its resource files if graph-build costs are needed. Do not confuse bundled CPU-only software-validation examples with measurements from your GPU.

Validation: 10 tests passed (metric correctness, encoder setup mocks, resource sampling/error handling and CUDA synchronization mock). A full TF-IDF/random CPU integration generated profiling outputs and verified their checksums. A new graph construction was profiled. True GPU/frozen-model profiling was not executable here; it must run on your machine. Notebook syntax checked; no live Jupyter kernel execution claimed.

Previous completed runs remain valid for retrieval-quality analysis. Their missing memory/latency metrics cannot be recovered retrospectively. If a previous run is still active, let it finish and keep its outputs before running this package. Five measured repeats default to a preliminary latency summary; increase configs/p1_03.json resources.repeats for a larger efficiency study.
