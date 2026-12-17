# Paper 2 — Exploratory Graph Reliance Audit

Input SHA-256: `fe083a9d99c266ba0d57d0bc8d243f1496f371a7951e82f7fc9a11aa0928161f`. Evaluated 4,155 validation queries and 1,133 global groups.

Equal-task macro E5 S@1: 42.2634%; graph S@1: 1.5742%.

Graph-only-correct/E5-wrong: 0.8184% (macro); graph-wrong/E5-correct: 41.5076% (macro).

Oracle-union E5+graph S@1: 43.0818% (macro), maximum opportunity relative to E5 0.8184 percentage points.

E5 vs graph top-1 agreement: 0.924% (macro). Top-10 overlap: 6.382% (macro).

**Limitations:** This is an exploratory, label-based oracle analysis. It does not demonstrate that any trainable selector can identify beneficial queries. Original language validation is pending. Paper 1 validation is previously inspected; no confirmatory claims.
