# GhaGraphNLP 2.0 — P1_01 split design and leakage audit

Extract into a NEW folder, preserving all contents. Open notebooks/P1_01_Grouped_Splits_and_Leakage_Audit.ipynb and use Restart Kernel / Run All. Python 3.10+, standard library only; no automatic installs, training, or embeddings. The notebook imports the supporting src module.

The included input bundle is a complete checksum-matched P1_00 reference run, with derived CSVs verified equal to the Windows run. For your Windows run itself, edit configs/p1_01.json input_run to its complete run folder. Read docs/Split_Contract_v1.md before interpreting the split.

Outputs go into a unique artifacts/splits/P1_01_* folder: split_audit_report.json, gate.json, split_manifest.csv, train.csv, validation.csv, test_candidate.csv, partition_statistics.csv, leakage_checks.csv, near_duplicate_review.csv, queries.csv, candidates.csv and observed_qrels.csv.

Reference result: 18,542 training pairs; 2,092 validation; 2,248 test candidates. Twelve exact-overlap checks pass. Thirty-eight punctuation-fold cross-partition groups require review. Structure passes; freeze, release and training remain BLOCKED. The old corpus has prior development exposure, so reshuffling does not produce an untouched holdout.

Run tests: python -m unittest discover -s tests -v
Three tests passed: changed artifact rejection, reproducible split/relevance outputs with valid references, and transitive grouping/leakage detection. Notebook cells executed sequentially in Python; live Jupyter kernel execution was not available here. Raw source/historical files were not edited. Output CSVs contain source text and are for your research workflow; original redistribution conditions remain unresolved.

After your run, share split_audit_report.json and gate.json from the NEWEST run folder. Keep previous runs.
