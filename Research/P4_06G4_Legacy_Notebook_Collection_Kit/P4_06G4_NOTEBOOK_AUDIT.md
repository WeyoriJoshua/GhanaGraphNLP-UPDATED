# P4_06G.4 — Evidence-based notebook audit

**Audited attachment:** `P4_Historical_Notebooks.zip` (13 `.ipynb` files; 23 archive entries including directory records; no notebooks executed in this review).

## Verified observations

- The executed P1_00 provenance audit recorded `status: BLOCKED`, `training_authorized: false`, and 5 source files. It performed data integrity checks and displayed bounded raw samples; the notebook does not implement model fitting.
- The executed P1_01 revised split notebook recorded 22,882 pairs across 12,229 groups, consisting of 18,561 train / 2,078 validation / 2,243 test candidates. The implemented exact, group, punctuation-related overlap checks reported zero, but the notebook's split report explicitly recorded `freeze_status: BLOCKED` and warned that resplitting a previously used corpus does not create a prospective untouched test set.
- The executed P1_02 graph-construction cell reported 18,561 training pairs, 500,650 edges, 0 held-out sentence nodes, and `model_training_performed: false`. This supports train-only graph construction for that recorded run.
- The executed P1_03 baseline notebook configured `partition: validation`, reported character-TF-IDF fit on training texts, and asserted `candidate_test_evaluated is False` and `neural_training_performed is False`. Later frozen-encoder notebook outputs also described encoding validation text and frozen, non-trainable models. These are execution-record evidence for development-stage partition separation, though external module implementations were not bundled with the notebooks.
- The other submitted notebooks largely contain unexecuted cells. Static descriptions of no-test access are useful as design intent but do not verify that a full local execution took place.

## Remaining uncertainty

The P1_00 historical manifest in `P4_06G3_PRE_SPLIT_RECORDS.zip` identifies **six different legacy notebooks**, each with a recorded filename, SHA-256 and size. None of those exact filenames appears in the uploaded 13-notebook collection. They may contain earlier combined-corpus model fitting or performance analyses. The current archive cannot resolve that earlier exposure.

**Conclusion:** Documented reconstructed-workflow partition separation: supported. Historical independence of 2,243 current test candidates: unresolved. Do not describe the current candidate test as a prospective untouched holdout; do not evaluate it on the basis of this notebook audit alone. The appropriate next step is targeted recovery/review of the six original notebooks.
