# GhaGraphNLP 2.0 — P1_00 v1.2

Extract into a NEW folder. Keep the folder structure. Open notebooks/P1_00_Data_Provenance_Schema_and_Integrity_Audit.ipynb, then Restart Kernel / Run All. The root is the notebook parent or current package directory; change PROJECT_ROOT if your working directory differs. Python 3.10+; standard-library engine, no automatic installs. The notebook requires the supporting src module in this ZIP.

This supersedes v1.1 for technical preparation only. Existing research and raw sources remain unchanged. Policy rationale and evidence are in docs/Policy_Change_v1_2.md. Configuration is in configs/p1_audit_v1_2.json.

Outputs in a unique artifacts/audits run folder: audit_report.json, gate.json, source_manifest.json, raw_records.csv, quarantine.csv, prepared_pairs.csv, duplicate_membership.csv, cleaning_ledger.csv, extra_fields_review.csv, ambiguity_review.csv and overlap_groups.csv. Do not call prepared_pairs a validated benchmark. Changes to review CSVs are not automatically imported; keep signed decisions for the next adjudication implementation.

Evidence: 22,964 originals; 58 quarantined; 22,906 complete; 24 duplicate excess merged in derived view; 22,882 unique pairs. Cleaning ledger has 1,135 changed fields, primarily NFC or whitespace, and includes the two U+009D removals. Extra fields remain pending. No split or model training is run.

Validation: repeat-run CSV equality, row conservation, raw hash preservation, artifact checksums and changed-source failure tests passed. Notebook code cells executed sequentially in Python; no live Jupyter-kernel execution was available here.
