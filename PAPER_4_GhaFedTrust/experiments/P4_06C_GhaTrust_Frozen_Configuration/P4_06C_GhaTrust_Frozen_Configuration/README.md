# P4_06C — GhaTrust fixed retrieval and validation calibration protocol

**Scope:** Development-only configuration lock. **No candidate-test evaluation or authorization**.

## Windows
Extract, enter folder containing `RUN_PREFLIGHT.ps1`, activate existing environment (if necessary), then:

```powershell
.\RUN_PREFLIGHT.ps1
```

This verifies train/validation integrity, audits historical three-fold selections, produces a deterministic consensus weight for each of eight methods, and writes `outputs/p4_06c_freeze/P4_06C_LOCK.json` plus `CONSENSUS_SELECTION.csv`. It never reads `test_candidate.csv`.

The reproducible experiment still requires pinning a concrete Hugging Face E5 revision/tokenizer, verifying the exact P4_02 ranking code, and creating **new validation query-level scores** using training-only fitted retrieval features and fixed method weights. The P4_02 OOF development scores **cannot** substitute for these validation scores. At this stage, validation calibration is not run.

## Optional later validation calibration (NOT ready until new validation evidence exists)

Place `validation_confidence_evidence.csv` in `inputs/` (with one row per method × pair × direction; 33,248 rows), columns `partition,method,language,direction,group_key,query_key,margin,success_at_1,candidate_count`. All `partition` values must be `validation`. Generate it from the frozen configurations rather than the train OOF results. Then:

```powershell
.\RUN_CALIBRATION.ps1
```

The script performs **descriptive conservative screening**, not a conformal or distribution-free coverage/risk guarantee. The accepted-group error bound is only a diagnostic under independence/exchangeability assumptions that remain unverified. No test evaluation is included or enabled.

## Frozen development-derived methods

| Method | graph alpha | lexical beta |
|---|---:|---:|
| text | 0 | 0 |
| graph | .01 | 0 |
| rewired_mean | .01 | 0 |
| permuted | 0 | 0 |
| lexical | 0 | .03 |
| graph_lexical | .01 | .03 |
| aligned_direct | .06 | 0 |
| aligned_direct_char | .06 | .03 |

All choices follow majority consensus of three historical inner-fold selected parameters, rather than silently copying one fold. They are exploratory development-derived choices, not an independent evaluation outcome.

## Audit boundaries

- No `test_candidate.csv` bundled, inspected, imported, or read.
- Requires explicit candidate-test release documentation before future test evaluation.
- Model hub revision, final candidate-pool construction, and validation prediction production still need to be implemented and independently audited.
- Original historical split gate remains BLOCKED for test release; this package does not override it.
- Primary group-any-error screening target .10; confidence level nominal .95.
- `P4_06C_LOCK.json` is a **configuration lock proposal**, not authorization for test evaluation.
