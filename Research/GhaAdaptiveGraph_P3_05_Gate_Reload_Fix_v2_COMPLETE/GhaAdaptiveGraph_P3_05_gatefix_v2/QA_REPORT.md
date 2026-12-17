# P3_05 quality assurance — executed in ChatGPT's CPU environment

## Verified program behavior

| Check | Result | Detail |
|---|---|---|
| Python syntax | PASS | `run_p3_05.py`, `p3_05_models.py` compiled |
| Focused unit tests | PASS | 6/6 tests covering rewiring, cross-edge removal, rank ties/nonfinite rejection, parameter parity, query matching, grouped bootstrap |
| Full-size graph rewiring preflight | PASS | 12,374 training-fold pairs; 6,001 nodes; 453,028 directed typed edges |
| Typed simple-graph degree invariance | PASS | Exact relation-specific directed in-/out-degree sequences unchanged; reciprocal within/cross relation structure retained |
| Full-size rewire coverage | PASS | 47,720 accepted relation-0 swaps; 65,626 relation-1; 113,168 paired cross-relation swaps; 73.97% of edge identities changed |
| End-to-end CPU hash smoke test | PASS | Four structural controls; one seed; two outer folds; five separately trained model branches; all finished |
| Model reloading and rank consistency | PASS | Freshly reloaded learned-gate model matched saved top-1 outcomes on every smoke-test query |
| Completed-fold resume | PASS | Identical command skipped every completed fold and recomputed aggregate analysis |
| Finite training/score guards | PASS | Each model loss/gradient/parameter is guarded; ranker rejects `NaN` and infinity |
| CUDA pretrained-E5 training | **NOT RUN** | GPU unavailable in this environment; must run on user's CUDA-enabled machine |
| Independent linguistic/untouched test | **NOT RUN** | Requires external data and independent expert judgments |

## Expected full-GPU experiment count

**Three seeds × [one original + two typed rewires + one cross-edge deletion + one no-edge] = 15 configurations.** Three grouped outer folds per configuration yields 45 fold evaluations. The default five model types yield 225 separately trained model/fold combinations; frozen E5 and three post-hoc gate interventions are evaluated without separate trainable models.

## Scientific safeguards

A small gain from the original graph over a degree-preserving rewire or no-edge control should be interpreted as exploratory and checked against per-seed variance. The current network encodes token co-occurrence, not verified bilingual alignment. The graph-free CapacityMLP is **parameter-matched** to R-GCN, but the computational pathways and inductive biases still differ. A retrained fixed-half-gate model is included; post-training gate interventions are diagnostic only.

A `COMPLETED_EXPLORATORY_P3_05` status in a user's run establishes execution under this protocol, **not** submission-ready scientific validation. Results cannot be taken as evidence of gate benefit unless matched structural and retrained gate contrasts support that conclusion.
