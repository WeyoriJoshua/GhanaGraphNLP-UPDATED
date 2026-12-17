# GhaTrust P4_02 — Out-of-fold confidence evidence extraction

This is a **separate copy** of the Paper 2 matched comparator code. It does **not** alter your previous Paper 2 files or run directories. All produced evidence is from nested grouped **development** folds; it is not an untouched protected test or a calibrated confidence model.

## Inputs

Copy your *unchanged* Paper 2 `inputs/train.csv` to `inputs/train.csv` in this package. Required columns: `pair_id,language,english,target,overlap_group_id,partition`; `partition` must be `train` in every row. `RUN_FULL.ps1` deliberately does not require old P2 output files, and omission of `--previous` leaves its optional retrospective audit inactive when the default previous-results file is absent.

## Local setup

From PowerShell in this folder using your active Python environment:

```powershell
pip install numpy pandas scipy scikit-learn psutil sentence-transformers torch
.\RUN_SMOKE.ps1
.\RUN_FULL.ps1 -Device cuda
```

The smoke run uses hashing vectors and 60 pairs/language, and is **never scientific evidence**. Full execution uses `intfloat/multilingual-e5-base`. The E5 model may need to download on first use. Both scripts run the nested grouped score pipeline with output in separate directories.

## Main deliverable

`outputs/p4_02_full_e5/P4_02_confidence_evidence.csv`: one row per outer-fold query and retrieval method, with language, direction, query/group key, outer fold, candidate count, top1 score, top2 score, margin, predicted candidate hash, success@1, MRR, Recall@10, and selected weights. `P4_02_INTEGRITY.json` documents provenance and counts. Original Paper 2 query outputs are never overwritten.

## Interpretation and caveats

- Raw scores and score margins are **not probabilities**. Calibration and threshold-selection belong to P4_03, with strict train/evaluation separation.
- Candidate pools are defined per language/direction **and outer fold**, so raw score confidence may be confounded by candidate-pool size. Analyze by task/fold and control for pool size.
- `group_key` may concatenate multiple overlap group IDs for an aggregated query. P4_03 should preserve those group memberships and avoid shared-group leakage when fitting any thresholds.
- The model and weight grids are reused from Paper 2; this does **not** constitute a new independent model comparison.
- Exact reconstruction of previous 37,080-query output requires the original identical `train.csv`, dependency behavior, fold configuration, and other prior experimental settings. Compare the exported keys/counts before making that claim.
- Do not use labels from outer evaluation folds to tune confidence selection rules.

## Verified local smoke test (2026-11-24)

With the supplied 18,561-row train.csv, the 60-pairs-per-language smoke command completed all 3 outer folds: **600 query evaluations**, 8 methods, status `SMOKE_TEST_NOT_E5`. The 30-pair subset can leave an inner training task with fewer than three records, triggering `Missing inner task ... (8/10)`; this reflects the smoke sample being too small and does not justify relaxing the task completeness check. Do not use smoke-mode performance as scientific evidence.
