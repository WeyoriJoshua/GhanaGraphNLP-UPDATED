# GhaTrust P4_06G — Dataset Governance Clearance and Evaluation Readiness

**Scope: governance evidence compilation only. Candidate-test evaluation remains BLOCKED.**

Run the package from Windows PowerShell inside this folder:

```powershell
.\RUN_AUDIT.ps1
```

Alternatively:

```powershell
python scripts/run_governance_audit.py --inputs inputs --output outputs/p4_06g_governance
```

Python 3.11 standard library only. No GPU, external network, downloads, or candidate-test CSV needed. The script does **not** read `test_candidate.csv`. It hashes and examines only included historical audit documents and frozen policy metadata.

Outputs: `P4_06G_EVIDENCE_AUDIT.json`, `P4_06G_GATE_REGISTER.csv`, `P4_06G_EVIDENCE_INVENTORY.csv`, `P4_06G_DECISION_RECORD.md`.

The expected status is `EVIDENCE_AUDITED_TEST_BLOCKED`; this means the evidence package is internally consistent, **not** that the data-governance questions are resolved. An altered or inconsistent frozen policy manifest makes the audit fail closed.

## What this stage can and cannot establish

The historical P1_01 split audit reports structurally disjoint train, validation, and test-candidate partitions, totaling 22,882 pairs. The P4_06F manifest fixes 80 validation-derived policies, the encoder revision `d128750597153bb5987e10b1c3493a34e5a4502a`, and 10% primary nominal group-risk screening target. The freeze remains test-blocked. The keyword search of historical scripts and reports provides *supportive evidence* but is **not a complete runtime access record**.

**Unresolved:** full historical exposure review, licensing and permitted data use, source provenance, human linguistic and relevance adjudication, semantic/document leakage, and appropriate accountable authorization. A reviewer must document the evidence and scope for each using `GOVERNANCE_ATTESTATION_TEMPLATE.md`. Do not treat filling the form as automatic approval. Even an eventually authorized retrospective holdout is not equivalent to a prospectively collected independent test set.

The package intentionally contains no test-candidate data, no evaluation code, and no authorization bypass.
