# Recommended simplified Paper 2 workflow

| Before | Consolidated stage | User commands | Purpose |
|---|---|---:|---|
| P2_00 artifact audit, P2_01 graph reliance, P2_02 candidate/rerank, P2_03a exploratory cross-fit | **A — Frozen exploratory evidence** | **0**, reuse completed outputs | Historical descriptive analyses; source provenance; no retraining |
| P2_03b preflight; grouping; fold-specific graph + text scores; inner utility training; outer prediction; resource profiling; metric tables | **B — Unified nested experiment** | **1** | Run `scripts/run_paper2.py` once with all languages |
| Future full E5 fold-derived experiments, multiple control/ablation configurations, uncertainty analysis | **C — Unified definitive model-development run** | **1 after implementation** | One runner with cached embeddings, repeated seeds, ablations, negative controls, statistical summaries |
| New protected test, independent linguistic validation, frozen protocol and final manuscript | **D — Independent final verification** | **1 after permissions/data available** | Never tune on final test or merge away human review |

**Important:** Stage C and D are PLANNED; only the consolidated Stage B runner is supplied in this package. If source scores or graph method change, repeat affected stages and invalidate stale caches. Each sub-experiment retains separate output files and provenance despite the one-command interface.
