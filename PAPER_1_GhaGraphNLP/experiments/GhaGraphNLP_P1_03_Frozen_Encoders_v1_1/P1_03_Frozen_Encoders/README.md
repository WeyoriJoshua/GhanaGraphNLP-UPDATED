# P1_03 v1.1 — frozen LaBSE and multilingual MiniLM enabled

Extract into a NEW folder. Open notebooks/P1_03_Frozen_LaBSE_and_MiniLM.ipynb and Run All. The package is self-contained, including matching split and graph inputs. No need to change the configuration to enable neural encoders: both are enabled and model download is permitted in this package.

Use your established PyTorch environment. Dependencies: numpy, scipy, scikit-learn, torch, sentence-transformers, huggingface-hub. The first notebook check reports missing packages; it does not install, uninstall or replace anything. First run downloads checkpoints if not cached; internet and adequate disk space are required. No model weights are bundled. To use existing local SentenceTransformer checkpoints instead, set local_path in configs/p1_03.json.

GPU is used when CUDA is available; otherwise the notebook runs on CPU and records that choice. Only one encoder is placed on the GPU at a time, with batch size 8. Models are stored on CPU between tasks. To reduce memory further, change each encoder batch_size to 4. There is no silent model replacement, hidden package installation, fine-tuning or candidate-test evaluation. Checkpoint revision is resolved and saved; encoder weights are frozen and inference_mode is used. Cached embeddings are reused across the two retrieval directions within a run.

Outputs retain the same names: baseline_report.json, task_metrics.csv, macro_metrics.csv, gate.json, query_metrics.csv, top10_predictions.csv, full score matrices and embeddings, graph_statistics.json, and resolved_encoder_identities.json. Every run gets a new artifacts/p1_03 folder. Share the new baseline report, macro/task metrics and gate after completion.

Validation: metric tests and mocked encoder setup tests passed; notebook syntax checked. Real neural checkpoint loading and GPU inference could not be executed in the authoring environment because torch/sentence-transformers were unavailable. No neural results are included or claimed. See docs/Protocol.md for evaluation definitions, and docs/CHANGE_v1_1.md for this revision.
