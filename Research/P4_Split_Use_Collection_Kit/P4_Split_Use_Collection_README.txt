P4 Split-Use Evidence Collection

This package prioritizes metadata, source code, run status, split audits and historical evidence from the provided 660-file inventory. It does not include the dataset text or the 2,243 test-candidate rows.

Extract both files to the same directory, then run in PowerShell:
  .\COLLECT_P4_SPLIT_USE_EVIDENCE.ps1

Upload P4_Split_Use_Evidence_Collection.zip produced locally. The script verifies SHA-256 values from the inventory before copying each file. CHANGED_HASH / MISSING records are reported rather than silently substituted. It does not prove the absence of historical test access and it grants no authorization.
