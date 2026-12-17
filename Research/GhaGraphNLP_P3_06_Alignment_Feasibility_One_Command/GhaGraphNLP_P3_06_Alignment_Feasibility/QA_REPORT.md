# P3_06 software quality and integrity report

## Verified in the construction environment

- `python -m unittest discover -s tests -v`: **7 of 7 passed**.
- Separate hash-backend, small-sample **end-to-end smoke** completed: leakage-safe partition manifest, training-only lexical EM, graph construction, binary-degree-preserving rewiring, three-step graph diffusion, candidate ranking, per-query and per-task outputs, grouped bootstrap, reviewer templates, and status marker.
- **Resume**: rerunning the same smoke configuration reused the completed fold and verified checksums.
- Annotation script tested with deliberately **synthetic labels** (2 reviewers for 2 sample pairs): reported `all_pairs_reviewed=false` and `two_reviewers_for_every_pair=false`, correctly declining to treat the partial annotations as complete.
- Baseline dataset SHA-256 matched P3_05 at `e66315039fe1ff897b4d0869aeb689fd649198cbbe8f69f6081eb5f3b84723e5`.

## NOT verified / NOT yet performed

- Full pretrained E5/CUDA pilot; external expert annotation; alignment error analysis using real human judgments; protected-test performance; new trainable GNN comparison; calibration of alignment confidence.
- The smoke-run metrics are **not** reportable research results. Never substitute synthetic annotation test data for actual human annotation.

## Correctness conditions

Run stops on corpus mismatch, absent P3_05 reference evidence, inconsistent configuration reuse, group leakage, non-finite similarity, invalid candidate ordering, missing paired queries, illegal reviewer token indices, or duplicate reviewer/pair combinations.

The P3_05 baseline files are copied into a **read-only-in-practice reference directory**. The P3_06 code reads and hashes them but never mutates them. There is no P3_05 checkpoint reuse or alteration of its training logs/results.

## Full-size topology stress test

On the actual group-held-out **Ga** training subset (4,412 pairs), the 2,000×2,000-vocabulary-cap alignment estimator completed five EM iterations, producing 2,974 retained edges. Degree-preserving rewiring performed all 2,974 requested swaps, changed about 85.68% of edge identities, and preserved both binary degree sequences and the global weight multiset. The sparse diffusion operator produced 9,881 nonzero entries. This is a *software stress test on real training data*, not an end-to-end E5 performance evaluation or human alignment validation.

The human annotation scorer was corrected and independently exercised with fabricated first-token labels for only two examples; it returned `PARTIAL_REVIEW_ANALYSIS`, not a completed review. **Synthetic annotations are not part of any research inference.**
