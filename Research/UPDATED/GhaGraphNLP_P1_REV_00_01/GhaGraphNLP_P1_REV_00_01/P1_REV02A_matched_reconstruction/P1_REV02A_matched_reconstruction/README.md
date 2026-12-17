# P1_REV02A — Matched-information reconstruction (diagnostic only)

Copy p1_rev02a_reconstruct.py into the scripts directory of your existing
GhaGraphNLP_P1_REV_00_01 project. Keep the existing core.py unchanged.
Run from the main project root, not the extracted package folder.

PowerShell:
```
.\.venv\Scripts\python.exe scripts/p1_rev02a_reconstruct.py --self-test
.\.venv\Scripts\python.exe scripts/p1_rev02a_reconstruct.py --allow-blocked-diagnostic
```

Requires numpy and scipy (already used by the audit). No model download, no
GPU, no new partition, no candidate-test retrieval scoring. Checks input training
fingerprint, audit output hashes, E5 embedding/archive manifest and configuration.
Uses existing validation-only candidate IDs and publisher-observed qrels.
Explicit diagnostic override required even if gate eventually passes.
Do not interpret results as confirmatory or publication-ready.

Methods: count path, binary path, count-IDF graph, binary-IDF graph,
flattened binary-IDF, aggregate aligned table, direct binary-IDF, lexical EM
(20 fixed iterations, uniform full target vocabulary initialization, no NULL),
reused E5 cosine and k=10 CSLS (full unlabelled validation pool).
The graph representation uses unique sentence nodes, whitespace tokens with
original case and punctuation, separate vocabularies and training-only IDF.
The EM training observations are aligned training pairs, retaining token counts.
The chosen full-vocabulary EM initialization and audit canonicalization are
explicit reconstruction decisions; original implementation may differ.
Sparse intermediates may become large, particularly for Ga. Run with other
memory-intensive applications closed. No resume support; if interrupted use
--output outputs/p1_rev02a_reconstruction_v2 rather than overwriting partial files.

Outputs:
- STATUS.json (only after successful full execution, output hashes)
- macro_metrics.csv, task_metrics.csv, query_metrics.csv
- operator_diagnostics.csv
- scores/<task>.npz (score matrices, ordered query/candidate IDs)

Keep score matrices on your computer for later dual-relevance sampling.
For a compact return archive send only STATUS.json, the CSVs and diagnostics.
Score matrices can later be shared if required and permitted. STATUS contains
hashes of matrices, but hashes alone do not enable independent score verification.
Outputs carry stable IDs, not raw text.

Synthetic self-test compares sparse EM against a separate dense reference,
checks graph flattening equivalence, OOV zero vectors and CSLS arithmetic.
It does not verify full-corpus execution or historical numerical reproduction.
No structural rewiring, LaBSE/MiniLM recomputation, inferential analysis, human
adjudication or prospective test is implemented in this increment.
