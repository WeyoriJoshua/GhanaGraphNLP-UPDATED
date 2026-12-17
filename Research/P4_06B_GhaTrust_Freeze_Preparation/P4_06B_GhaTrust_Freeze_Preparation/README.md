# GhaTrust P4_06B — Frozen Evaluation Preparation (NO TEST ACCESS)

**Status: PREPARATION ONLY. No confirmatory/holdout evaluation has been authorized or executed.**

## This package does
- Includes original user-supplied, audited `train.csv` (18,561) and `validation.csv` (2,078), **not** `test_candidate.csv`.
- Verifies SHA-256, row counts, global groups, required schema, empty fields, partition labels, language coverage, duplicate pair IDs, and train/validation text/group overlap.
- Captures the original dataset gate (which explicitly says `freeze_status=BLOCKED`).
- Writes `outputs/p4_06b_preflight/P4_06B_PREFLIGHT.json`.
- Records a **draft** scientific freeze plan in `FROZEN_PROTOCOL_DRAFT.json`.

## This package does NOT do
- Does not open, copy, read, import or evaluate `test_candidate.csv`.
- Does not fit a calibration threshold or rerun embeddings: P4_02 selected graph weights **per development fold**, not one globally validated frozen test-time configuration.
- Does not override licensing, provenance, human validation or historical authorization gates.
- Does not guarantee nominal group risk; statistical assumptions need independent justification.

## Windows PowerShell
Open the extracted `P4_06B_GhaTrust_Freeze_Preparation` directory containing this README, then run:

```powershell
python --version
.\RUN_PREFLIGHT.ps1
```

Or bypass PowerShell policy:

```powershell
python scripts/p4_06b_preflight.py --inputs inputs --output outputs/p4_06b_preflight
```

Expected status: `PREPARED_BLOCKED`, **not** `COMPLETED_CONFIRMATORY`.

## Scientific blockers before P4_06C
1. Audit the exact historical code versions of P4_02 and P4_04 and lock their hashes.
2. Define a fixed retrieval configuration from training-only evidence: fold-specific tuning values are not a deployment policy.
3. Prespecify threshold-fitting rules using validation **without** testing on candidate-test.
4. Obtain explicit test authorization/provenance/licensing and document the historical exposure limits.
5. Decide whether the available candidate set is a qualified retrospective holdout, rather than a genuinely new prospective test.
6. Confirm full within-language candidate-set difficulty and human relevance adjudication where possible.

After running, share `P4_06B_PREFLIGHT.json`. Do not copy `test_candidate.csv` into this project at this stage.
