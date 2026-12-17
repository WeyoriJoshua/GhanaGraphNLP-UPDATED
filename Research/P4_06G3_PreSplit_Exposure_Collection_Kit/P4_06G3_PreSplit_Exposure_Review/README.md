# P4_06G.3 — Pre-split historical exposure review

## Current evidence-based decision
**Historical exposure unresolved; test execution NOT AUTHORIZED by this review.** The final revised split has structurally disjoint train, validation and test-candidate records. Later run manifests show intended train/validation-only use, but such evidence does not by itself reconstruct older model development on the previously available full corpus.

## New finding from 660-file inventory
21 inventoried files have filesystem modification times earlier than **2026-11-02 UTC**. They include provenance/data audits, gates, settings, notes and scripts. File timestamps establish neither creation order nor actual execution (copied files can retain timestamps). The candidate-test contents are not needed for this targeted review.

## Explicitly available early code
The supplied `025_provenance_audit.py` and `029_provenance_audit.py` define a P1_00 source audit that computes SHA-256, checks provenance declarations, and profiles source CSVs. These files contain no model fitting procedure. This is **limited source-code evidence**, not proof that no other early scripts fitted models.

## Required next determination
Inspect pre-split audit reports and configuration inputs for `status`, `training_authorized`, `model_fit`, `train`, `test`, `evaluation` and for signs of learning or selection using the entire corpus. Identify any other early unindexed notebooks, result tables or runs (the 660-file inventory is a filtered metadata index). If prior full-corpus model experiments affected P4 model choices, declare that historical test candidates may have influenced development.

## Publication options
A reproducible **retrospective evaluation** may be reported only with explicitly documented exposure uncertainty and with no tuning based on the resulting outcomes. It is not prospective external validation or a formal risk guarantee. Independent confirmation requires a genuinely untouched dataset and a valid protocol. Source-rights documentation and linguistic adjudication are separate matters.

## How to collect evidence
1. Extract the package on the same Windows system that generated the inventory.
2. Open PowerShell inside `P4_06G3_PreSplit_Exposure_Review`.
3. Execute `./RUN_COLLECT.ps1` (or ` .\RUN_COLLECT.ps1` in PowerShell).
4. Upload `outputs/P4_06G3_PRE_SPLIT_RECORDS.zip` and `outputs/P4_06G3_COLLECTION_REPORT.json`.

The collector checks **exact recorded paths and SHA-256**, skips missing/modified entries, only copies small allowlisted evidence files, never loads `test_candidate.csv`, and never grants evaluation authorization.
