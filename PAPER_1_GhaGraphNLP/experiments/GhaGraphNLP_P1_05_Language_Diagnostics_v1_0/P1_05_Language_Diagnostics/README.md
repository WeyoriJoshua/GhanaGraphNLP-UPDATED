# GhaGraphNLP P1_05 v1.0

Extract the whole ZIP into a new folder. Open notebooks/P1_05_Language_Diagnostics_and_Review.ipynb, select your existing Python environment and Run All. Inputs are bundled and selected automatically. If dependencies are missing, install requirements.txt in your chosen environment first; the notebook does not modify packages.

This stage reuses frozen validation results. It does not run encoders, train models or evaluate the candidate-test partition. Baseline artifacts are checksum-verified, and four consumed split resources are verified against the baseline-linked split gate. Other split artifacts are not bundled or claimed to be verified here.

Outputs: query_diagnostics.csv; length_band_summary.csv; coverage_band_summary.csv; disagreement_summary.csv; linguistic_review_queue.csv; diagnostic_report.json; resource_environment.json; resource_phases.csv; resource_benchmarks.json; gate.json. Resource availability is described by the reports. Sampled RAM can miss transient peaks. No energy or FLOPs measurements are claimed.

Top-one success is against observed publisher qrels; unannotated alternatives may be correct. Counts pooled over queries differ from equal-task macro means. Word-token coverage is a diagnostic heuristic. Do not use these summaries as causal explanations or automatic judgments of translation quality.

The review queue contains targeted cases and blank review fields. Independent linguistic validation is not complete. Preserve the generated queue, edit a copy for expert review, and record reviewer/date/judgments. Training and publication decisions are not authorized by this diagnostic completion gate.

reference_outputs are bundled results computed on the analysis host. Run All writes new outputs under outputs/P1_05_... with your machine's resource measurements. ZIP your new run folder for review, without including the inputs again.

Tests: python -m unittest discover -s tests

Install psutil on Windows to obtain sampled process RAM; when no supported RAM reader is available the metric is explicitly unavailable.
