# GhaGraphReliance Paper 2 — P2_00/P2_01 reproducible package

## What is included
- `RESEARCH_PROTOCOL.md`: scope, definitions, controls, limitations and next-stage roadmap.
- `scripts/p2_01_audit.py`: complete validation-only graph/text complementarity audit.
- `notebooks/P2_01_Graph_Reliance_Audit.ipynb`: notebook entry point for Windows/VS Code/Jupyter.
- `outputs/`: actual executed findings from the supplied Paper 1 ZIPs (summary, query/task tables, integrity log and report).

**Input ZIPs are intentionally NOT redistributed** with this package. They contain GhanaNLP-derived text and experimental matrices; preserve your originals locally.

## Windows PowerShell (Python 3.11)

Extract this package beside these previously recovered files:
- `GhaGraphNLP_Verification_Bundle.zip`
- `GhaGraphNLP_Final_Split_Evidence.zip`

From the extracted package folder, run:

```powershell
python -m pip install numpy pandas
python scripts/p2_01_audit.py `
  --bundle "C:\Users\Admin\OneDrive\Desktop\PhD\GhaGraphNLP_Verification_Bundle.zip" `
  --splits "C:\Users\Admin\OneDrive\Desktop\PhD\GhaGraphNLP_Final_Split_Evidence.zip" `
  --out "outputs"
```

Adjust only the paths if the ZIP archives live elsewhere.

The script will fail loudly if score matrices or candidate IDs disagree, if positives are missing, or if the query count differs from 4,155. It reads only the **validation** qrels from the revised split. It does not use `test_candidate.csv`.

## Expected reproduction cross-checks
- Macro E5 S@1: `0.4226343152`
- Macro graph S@1: `0.0157419470`
- Query count: `4155`; global groups: `1133`
- Graph-only correct and E5 wrong (macro): `0.0081835037`
- Label-informed E5/graph oracle union (macro): `0.4308178189`

These are **observed outputs of the run in this package**, not hardcoded into the analysis calculations.

## Outputs
- `query_level_reliance.csv`: 4,155 queries; IDs, graph/E5 outcomes, margins, agreement, oracle labels
- `task_complementarity.csv`: ten language-direction summaries
- `input_integrity.csv`: cross-method alignment diagnostics
- `summary.json`: macro and pooled results, source SHA-256, wall-clock runtime
- `REPORT.md`: compact findings and limitations

No new neural training, graph re-optimization, statistical significance testing or linguistic annotation has been completed in this stage.
