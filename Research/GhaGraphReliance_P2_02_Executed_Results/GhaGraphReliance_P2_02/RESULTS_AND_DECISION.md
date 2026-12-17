# GhaGraphReliance P2_02 — Verified exploratory results

**Scope:** 4,155 previously inspected validation queries; ten language-direction retrieval tasks; publisher-observed relevance; original archived E5 and graph-path score matrices. Input SHA-256 verification and exact recovery of Paper 1 E5 and graph macro Success@1 passed.

## Candidate-level opportunity
| E5 shortlist | Observed correct translation in shortlist (macro) | Graph score selects correct top-1 within E5 shortlist (macro) |
|---|---:|---:|
| Top 1 | 42.2634% | 42.2634% |
| Top 5 | 56.7981% | 14.4259% |
| Top 10 | 60.8637% | 9.1740% |
| Top 20 | 66.0053% | 5.8026% |

The first percentage is an *oracle ceiling* for any reranker restricted to the fixed E5 shortlist under publisher-observed labels, not an achievable score or a result for a trained model. The second uses the original graph scores to rank candidates *only within* that shortlist. Its poor performance supports investigating graph reliability rather than assuming beneficial reranking.

## Fixed fusion observations
- E5-only macro Success@1: **42.2634%**, macro MRR: **0.490000**.
- Graph-only macro Success@1: **1.5742%**.
- Among the examined (post-hoc) fixed settings, rank-percentile fusion of E5 with a graph weight of **0.005** on E5 top 10 attained **42.3416%** macro Success@1, an observed difference of **+0.0782 percentage points**; corresponding MRR approximately **0.490668**.
- This tiny gain was found by testing many weights on the same validation data; it is not an independently confirmed improvement and may be selection noise.
- Several language-direction tasks worsened at that weight, even though Fante local-to-English improved descriptively. Do not claim consistent language-level benefit.
- A 5% rank-percentile graph weight produced a substantial drop in observed accuracy, illustrating how rank-scale fusion can become graph-dominated even at seemingly small weights.

## Decision
**Do not claim validated fusion improvement.** Proceed next to out-of-fold graph utility feature construction and a matched text-only selector; only then compare selector designs under grouped held-out evaluation. Preserve current results as exploratory diagnostics. Await independent linguistic review and a defensible final evaluation for confirmatory statements.
