# P4_06G.4 — Legacy publication notebook collection

The earlier `P4_Historical_Notebooks.zip` contained **13 reconstructed-workflow notebooks**, not the six legacy notebooks listed in the original 1 November 2026 `historical_source_manifest.json`. This collector searches for those six exact historical filenames and checks their bytes against the recorded hashes. It does not open any dataset or execute notebooks.

From PowerShell inside this folder:

```powershell
.\COLLECT_LEGACY_NOTEBOOKS.ps1 -Root "C:\Users\Admin\OneDrive\Desktop\PhD"
```

The script writes `outputs/P4_06G4_Legacy_Notebooks.zip` if it finds at least one matching notebook, plus `outputs/P4_06G4_Legacy_Search_Report.csv`. Upload both files. If nothing is found, upload the CSV; the original notebooks may be stored in an archived ZIP or an older directory outside the selected root.

**Privacy:** Saved Jupyter outputs may include raw dataset examples, paths and secrets. Review the collected files before sharing. This code copies notebooks as-is; it does not remove notebook outputs. Do not share credentials.

The SHA-256 comparisons are provenance checks, not evidence that the notebooks were executed or that they did not access held-out examples.
