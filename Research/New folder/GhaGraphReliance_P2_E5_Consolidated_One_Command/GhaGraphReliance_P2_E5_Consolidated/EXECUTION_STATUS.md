# Execution status — 2026-11-10

**Full pretrained multilingual E5 pipeline: NOT EXECUTED here.** The environment lacks `sentence-transformers` and cached `intfloat/multilingual-e5-base` model weights; no E5 metrics are reported.

**Executed:** CLI and Python compile checks; two-fold Ewe 45-pair **hash-smoke** path check. Status `SMOKE_TEST_COMPLETED_NOT_RESEARCH`, 90 smoke test query records, no group leakage found, and all output files produced. **Do not quote smoke numbers in the manuscript**.

**Next required step:** execute the real frozen E5 backend locally with the README command; upload the `outputs/e5_all_five` results. The original Paper 1 dataset is bundled unchanged and checked by SHA-256 at runtime.

**Important interpretation:** E5 is a *frozen pretrained baseline* (no fine-tuning); the training-derived split affects candidate pools and graph construction, not representation training. Selection weight alpha=0.005 remains a prior exploratory choice. Do not call this a protected-test experiment.
