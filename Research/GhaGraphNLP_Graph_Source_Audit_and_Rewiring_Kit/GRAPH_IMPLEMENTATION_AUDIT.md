# GhaGraphNLP Paper 1 — graph source-code audit

## Inputs and provenance

The uploaded `graph_utility.py`, `paired_analysis.py`, `resource_monitor.py`, validation query/candidate/qrel CSVs, and training CSV were inspected. All four corpus CSVs match the SHA-256 values in `gate.json`. `baseline_query_metrics.csv` and `baseline_baseline_report.json` match `baseline_gate.json`; the split gate hash matches the baseline report's recorded `input_split_gate_sha256`. The code compiles.

## Algorithm verification

`graph_utility.scores()` implements

`L2( L1(Q) × L1_rows(Bs.T) × L1_rows(T) × L1_rows(Bt) ) × L2_rows(C).T`

where `Bs` and `Bt` are training sentence-by-token count matrices and `T` is the training sentence translation adjacency. Local-to-English inference transposes `T` and swaps the incidence matrices. `Q` and `C` are produced using vocabularies fitted **only on training sentences**. Candidate ranking uses stable descending-score ordering after sorting stable IDs. The observed relevance sets are applied only in `evaluate()`, not in scoring.

The graph node inventory reconstructed from the training CSV is 97,764 nodes and 500,650 directed edges (before weighted multiplicities); this matches the manuscript. The original graph-path macro Success@1 reconstructed from the recovered inputs is 0.01574194695 (1.574194695%), and MRR is 0.0414060609.

### Important implementation/documentation distinction

`graph_arrays()` constructs topology by looping over `set(t.split())`, thus storing one containment endpoint per distinct token per sentence. It does **not** store a numeric occurrence-count edge weight in this reconstructed topology. By contrast, `CountVectorizer` in the retrieval operator preserves within-sentence token frequency. The manuscript should clarify this distinction: graph topology uses unweighted distinct containment endpoints, while the evaluated incidence matrices use token-count weights. A persisted graph exporter with weighted edges, if claimed, must be checked separately. This issue does not by itself invalidate the reproduced retrieval scores.

The retrieval operator is a training-derived lexical incidence propagation method, not a trained graph neural network or an expert-validated semantic graph.

## Rewiring implementation

`rewire()` performs endpoint swaps on *binary* training translation edges; it preserves row and column degree exactly, rejects conflicting/duplicate swaps, and requests ten accepted swaps per translation edge. All non-translation relations remain fixed. Independent seed changes are repeatable given fixed source and library versions. The code enforces degree preservation, but it does not establish formal Markov-chain mixing or that 30 final edge realizations are statistically independent draws from a uniform degree-constrained graph ensemble.

The companion `extended_rewiring.py` runs additional seeds *without editing the supplied original code*, produces per-seed/per-task results and diagnostics, and avoids the candidate-test split.

## Executed extension (small validation run)

Three **new** rewiring seeds (20261201–20261203) were executed using the recovered training and validation data. The graph-path original macro Success@1 was 1.574194695%; the mean of these three new rewired controls was 0.279199734%, yielding 1.294994961 percentage points difference. These are **new exploratory results from three additional seeds**, not a replacement for the manuscript's original three-seed comparison (reported rewired mean 0.325%). No significance test or protected final evaluation is claimed from these three additional runs.

An attempted 30-seed run exceeded the tool execution limit and is **not reported as completed**. Run it locally using the instructions below. Only integrate its results into the manuscript after auditing its `rewiring_diagnostics.csv`, aggregate summaries, and cross-seed variability.

## Windows rerun instructions

Inside the folder containing this package's Python and input files:

```powershell
python -m pip install numpy pandas scipy scikit-learn psutil
python extended_rewiring.py --inputs . --output ..\P1_07_Rewiring_30_Results --seeds 30 --first-seed 20261201
```

Outputs: `per_task_rewiring.csv`, `per_seed_macro.csv`, `rewiring_diagnostics.csv`, and `summary.json`. Outputs are written to a separate directory and original files remain unchanged. This run does not train neural models.

## Remaining scientific limitations

1. Current candidate-test split has `freeze_status=BLOCKED`: results are validation-stage only.
2. Source-level graph-path audit confirms the implemented operator, not the linguistic correctness of its observed positives.
3. Larger rewiring ensembles and diagnostics are recommended, along with a discussion of edge-swap mixing and edge-retention rates.
4. Do not claim semantic superiority, GNN training, or independent linguistic validation.
