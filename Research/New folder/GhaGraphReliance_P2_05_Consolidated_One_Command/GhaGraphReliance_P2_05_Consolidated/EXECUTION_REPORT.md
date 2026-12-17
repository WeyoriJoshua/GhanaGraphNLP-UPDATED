# P2_05 — Completed checks and pending full experiment

## Executed here

1. Python compiled `run_p2_05.py` and the unchanged reference runner.
2. Existing-E5 audit completed on the uploaded **37,080-query** record set with **1,500 paired group bootstrap replications** across **9,893 recorded group keys**. Input metrics were not regenerated from neural embeddings.
3. A **36-pair Ewe, non-E5** smoke test completed using **two outer folds, two inner folds, one degree-preserving rewire**. Its goal was to catch code errors, not produce manuscript evidence. It processed 72 query observations and verified zero overlap between outer fold training/evaluation overlap-group IDs.

## Paired audit results (exploratory)

| Comparison | Point estimate | 95% grouped bootstrap interval |
|---|---:|---:|
| Prior fixed fusion − E5 Success@1 | +0.3914 percentage points | +0.2833 to +0.5043 pp |
| Prior fixed fusion − text-only selector Success@1 | +0.1520 pp | +0.0835 to +0.2175 pp |
| Prior graph-aware − text-only selector Success@1 | −0.0116 pp | −0.0724 to +0.0457 pp |
| Prior fixed fusion − E5 MRR | +0.003925 | +0.003284 to +0.004565 |

These intervals describe variation in the **previously inspected exploratory experiment**, not a structural attribution result or protected confirmation.

## Not executed here

**The five-language, pretrained-E5, degree-preserving structural attribution experiment is not yet executed.** It is implemented in `scripts/run_p2_05.py` and can be run once using the README command. The earlier E5 results do not contain candidate-score matrices, so source-fold scores must be recomputed.

## Reporting decision

Do not publish graph structural attribution conclusions until the full E5 outputs `structural_query_metrics.csv`, `rewiring_checks.csv`, `inner_alpha_selection.csv`, and `paired_group_bootstrap.csv` have been independently audited.
