# P3_04 code package quality assurance

## Executed in this environment

1. **Forward-and-backward unit test** of the original per-edge R-GCN matrix operation versus the new per-relation node transform: PASS in empty, one-edge, 30-edge and 120-edge cases (largest forward absolute deviation `7.45e-09` in tested CPU cases); gradient allclose within `2e-5`.
2. **Full hashed-embedding smoke test:** original, rewired and no-edge control branches all produced finite model metrics across both group-separated folds, using 12 or more grouped samples per language, six original training functions run on tiny inputs. *Not pretrained-E5 performance results.*
3. **Gate diagnostics smoke:** all three structural controls completed learned/forced-closed/forced-open/fixed-half prediction evaluation; 120 per-language activation summaries and 20 gate behavior-band records for original seed 42; **zero** learned-gate prediction disagreements against saved metrics in the smoke test.
4. **Paired structural analysis smoke:** 14 within-seed method-control contrasts generated with matched query identities.
5. **Resume and provenance smoke:** imported one completed old fold, ran only missing fold, completed remaining control and diagnostics successfully.
6. **Actual archived input-result reuse:** the five completed P3_03 configurations (three original, two rewired) were recognized from the extracted historical archive as complete and configuration matching and classified as `reused_legacy`; these configurations were not rerun.
7. **Syntax compilation:** Python scripts and tests compile.

## Not executed here

- Full multilingual-E5 GPU training of the four missing control/seed configurations.
- CUDA memory profiling on the user's RTX 3060.
- Learned-gate ablation on all historical pretrained-E5 checkpoints (requires the trained SentenceTransformer in the user's environment).
- Confirmatory protected-test evaluation, linguistic human review or retrained gate-off/gate-fixed model variants.

The smoke outputs and tests are intended as execution QA, not publication findings.
