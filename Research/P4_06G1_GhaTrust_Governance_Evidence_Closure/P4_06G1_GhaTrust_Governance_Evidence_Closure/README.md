# P4_06G.1 — Governance evidence closure (preparation only)

This package preserves the P4_06G `NOT_AUTHORIZED` decision, supplies structured registers and human-review protocols, and collects **metadata only** from historical files on the user's local machine. It deliberately does not include or read test-candidate data, and it never approves testing automatically.

## Current evidence
- Documented: partition structural integrity and frozen model/policy checks.
- Still unresolved: historical runtime exposure, provenance/licensing, linguistic relevance assessment, document/domain/semantic leakage, accountable owner/institutional authorization.
- Formal risk-control guarantees remain **NOT ESTABLISHED**.

## Windows PowerShell
From folder containing this README:

```powershell
.\RUN_REVIEW.ps1
.\RUN_COLLECT_LOCAL.ps1 -PhdRoot 'C:\Users\Admin\OneDrive\Desktop\PhD'
.\RUN_REVIEW.ps1
```

`RUN_COLLECT_LOCAL.ps1` inventories **file paths, sizes, timestamps and SHA-256** of relevant audit manifests/logs/source metadata. It excludes `test_candidate.csv`, `test.csv`, `validation.csv`, `train.csv`, virtualenvs, bulky outputs, and does not open dataset contents. The inventory is not evidence of actual run-time access; inspect the referenced files separately with accountable reviewers. The scanner intentionally avoids recursive traversal of virtual environments.

Human reviewers must add evidence paths to the register and complete the accompanying forms. The review script checks only format and existence of referenced evidence, never decides rights or independence. `NOT_AUTHORIZED` remains unchanged even if all fields are populated.

## Outputs
- `outputs/P4_06G1_READINESS_REPORT.json` (machine-checkable completeness, always blocked)
- `outputs/P4_06G1_READINESS_REPORT.md`
- `outputs/P4_06G1_LOCAL_CANDIDATE_EVIDENCE.csv` (optional local collection)

## Scientific caution
These materials support governance work. Without permission and documentation, the 2,243 candidate-test pairs must not be evaluated; the existing test partition cannot be described as independently validated.
