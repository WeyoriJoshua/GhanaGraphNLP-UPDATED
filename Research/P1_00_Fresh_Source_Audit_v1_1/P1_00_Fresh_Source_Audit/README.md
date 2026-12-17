# P1_00 fresh-source audit revision 1.1
Extract this complete ZIP into a NEW folder. Open notebooks/P1_00_Data_Provenance_Schema_and_Integrity_Audit.ipynb and use Restart Kernel / Run All. It uses the package root when started in notebooks or the package root; otherwise set PROJECT_ROOT explicitly. No package installations or model training occur.

Five raw source files are byte-for-byte copies of the fresh uploaded DATASET.zip, preserving their original names. The blueprint includes the project instructions in section 21. The configuration maps Twi in the reverse direction to the other four languages. Provenance fields and human approvals remain empty intentionally; do not mark them complete without evidence.

The executed audit report contains all 22,964 raw row mappings, including missing translations, and remains BLOCKED. These are candidate records, not a validated corpus. data/review/issue_review.csv contains flagged records; filling it is not yet automatically applied by the engine. Raw text and extra fields are preserved. No records were deleted, no splits created, and no alternative translation accepted.

Review the extra Fante field, missing translations, repeated IDs and duplicates with competent language reviewers. Complete provenance against source repository revisions and actual licence evidence. Future notebook revisions must import adjudication decisions explicitly and separately construct reviewed derived data. The existing conservative gate still blocks any multiplicity pending that work.

Validation: strict UTF-8 and CSV parsing completed on all five sources; all 22,964 records reached the mapped audit; source hashes checked unchanged. The notebook code was updated but has not been rerun through a Jupyter kernel here. This bundle contains source text: respect its original redistribution terms.
