# GhaTrust P4_06F — Validation Policy Freeze and Test Authorization Review

**Status: TEST BLOCKED.** This package freezes existing development-selected settings and validation-derived 10% group-risk screening policies. It does not test on candidate-test data, grant authorization, or establish a risk guarantee.

## Usage (Windows PowerShell)

Extract the ZIP. Open PowerShell in the directory containing `RUN_FREEZE.ps1` and run:

```powershell
.\RUN_FREEZE.ps1
```

Or run directly:

```powershell
python scripts/freeze_policy.py --inputs inputs --output outputs/p4_06f_freeze
```

Requires Python 3.11, `numpy`, and `pandas`. No GPU or download required.

## Files

The inputs include the P4_06C development lock, model selection consensus, P4_06D full validation evidence, validation screening thresholds, and status files. **The test-candidate data are not included.**

Generated outputs:
- `P4_06F_FROZEN_POLICY_MANIFEST.json`: input hashes, model revision, frozen weights and policy metadata
- `P4_06F_POLICY_REPLAY.csv`: independently recalculated accepted queries, groups and errors for all 80 policies
- `P4_06F_PRIMARY_LANGUAGE_COVERAGE.csv`: validation-only coverage for primary method
- `P4_06F_AUTHORIZATION_REVIEW.json`: governance gate and unresolved questions
- `P4_06F_STATUS.json`: run outcome

The configuration manifest is **tamper-evident by SHA-256**, not cryptographically signed and not an authorization certificate. Keep a read-only copy and separate dated sign-off record. Any change to the inputs should invalidate the recorded digests and require a new version, not a silent overwrite.

## Scientific interpretation

These policies were fitted and described using the same validation labels; reported validation coverage and error can be optimistic. The screening bound does **not** establish formal test-time error control. No candidate-test access or final evaluation is permitted until governance clearance; candidate-test historical independence has not been fully demonstrated.

The protocol fixes `aligned_direct_char` as primary, text as comparator, 10% group-any-error target, strict acceptance `margin > threshold`, pinned revision `d128750597153bb5987e10b1c3493a34e5a4502a`, and the ten language-direction tasks. It preserves abstain-all outcomes, including all Ga tasks.

## Next stage

Close licensing, source provenance, human linguistic assessment, historical exposure and authorization. Only after explicit approval should a **separate** candidate-test evaluation package be issued, with model and policy manifest verified without changing the policy based on test outcomes.
