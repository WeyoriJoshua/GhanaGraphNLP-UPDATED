# P4_06D — Frozen E5 Validation Evidence and Calibration

**Scope:** Train-only retrieval fitting; validation query confidence and calibration. **Candidate test remains BLOCKED.**

This package includes the exact training and validation CSVs from P4_06C, original source modules from P4_02, an updated frozen lock with locally verified E5 revision `d128750597153bb5987e10b1c3493a34e5a4502a`, and a new execution driver.

## Windows PowerShell (from folder containing these scripts)

```powershell
python -m pip install -r requirements.txt
.\RUN_SMOKE.ps1
.\RUN_VALIDATION.ps1
.\RUN_CALIBRATION.ps1
```

The smoke uses hash embeddings and small subsets; it is **not** scientific evidence, and calibration refuses it. Full validation requires NVIDIA CUDA and a cached pinned Hugging Face snapshot at `%USERPROFILE%\.cache\huggingface\hub\models--intfloat--multilingual-e5-base\snapshots\d128750597153bb5987e10b1c3493a34e5a4502a`. The script calls the original score operators, in particular the E5 prefix `query:` and `passage:` and normalized embeddings.

Outputs:
- `outputs/p4_06d_full/validation_confidence_evidence.csv` — query-method confidence, top-two scores, correctness, group identifiers.
- `outputs/p4_06d_full/TASK_COUNTS.csv`, `RUN_STATUS.json`.
- `outputs/p4_06d_calibration/VALIDATION_SCREENING_THRESHOLDS.csv`, `CALIBRATION_STATUS.json`.

### Methodological safeguards

1. No test CSV is bundled, referenced by path, or loaded. The historical freeze authorization stays false.
2. Train/validation file SHA-256 and copied historical scorer source SHA-256 verified before scoring.
3. Each language direction retrieves from the **complete validation within-language candidate pool**, not a sampled pool. Multiple positives for a repeated query are preserved using unique query semantics.
4. We expect **4,155 unique validation language-direction queries** (the English-to-local direction has one repeated English query); hence **33,240 records** across eight methods, not the incorrect 33,248 pair-based figure.
5. Margins are within-pool raw score differences and not calibrated probabilities.
6. Validation-only screening uses observed labels for fitting; do not interpret validation screening results as independent risk validation or a formal guarantee. No confirmatory claims are authorized.
7. Pinned cached E5 snapshot was verified by user; **historical P4_02 model revision equivalence is still unknown**. Package references original score functions but full SentenceTransformer sentence embedding consistency should be numerically compared against the historical implementation before scientific acceptance.
8. The full method evaluates rewired controls using five fixed random replicates. Set the original environment to avoid changed dependencies.

### Known limitations

- The historical corpus exposure and licensing/linguistic-data governance freeze remain blocked.
- The source has no checkpoint/resume. Re-execution overwrites output only after completing scoring; progress logs show tasks.
- Calibration group upper bounds rely on assumptions not established here; no risk guarantee.
- Model snapshot is read from the default Hugging Face cache. Users with a different HF_HOME need to configure the path after review.
