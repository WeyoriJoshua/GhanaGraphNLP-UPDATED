# GhaGraphNLP 2.0 — retain punctuation and begin graph work
Extract this ZIP into a NEW folder and keep the structure.

1. Open notebooks/P1_01_Revised_Grouping_and_P1_02_Training_Graphs.ipynb.
2. Restart Kernel / Run All. The notebook imports the src modules and requires Python 3.10+; no automatic installs or GPU needed.
3. It generates a new split run, then an exploratory graph from that new training partition. No models are fitted.

If the kernel starts outside this package, set PROJECT_ROOT in the first code cell. To use your own COMPLETE P1_00 run, edit input_run in configs/p1_01.json. Do not mix gates and outputs from different runs.

New outputs are artifacts/splits/P1_01_*/ and artifacts/graphs/P1_02_*/. Share split_audit_report.json, graph_report.json and each corresponding gate.json after your run. Earlier bundled reference runs are provided for comparison only.

Reference revised split: 18,561 train / 2,078 validation / 2,243 test_candidate; 22,882 total. All 14 implemented overlap checks pass, including punctuation-fingerprint isolation. Training graph: 97,764 nodes / 500,650 directed edges. No held-out sentence nodes. Candidate test remains provisional because the corpus was used historically. Licence/provenance and review limitations remain documented, not silently cleared.

Raw/derived P1_00 text is preserved; punctuation fingerprints only constrain split assignment. Consult docs/DECISION.md. Surface tokens are whitespace-delimited and preserve punctuation; they are not linguistically segmented words. Standard-library modules build CSV graphs suitable for subsequent analysis. Do not infer model effectiveness from graph statistics.

Validation: grouping/order-invariance and empty-fingerprint tests passed; all 22,882 records retained; input and output artifact checks passed; full split and graph construction executed. Jupyter kernel execution was unavailable in the authoring environment. Older research files were not edited.
