# P4_07C: Controlled statistical reanalysis of GhaTrust validation evidence

**Status:** Existing validation reanalysis COMPLETE; active-permutation full E5 diagnostic NOT YET EXECUTED; candidate test NOT ACCESSED.

## Data and statistical design
The original `validation_confidence_evidence.csv` has 33,240 method-query records across eight configurations (4,155 unique queries per method, ten language–direction tasks). We match retrieval outcomes for identical `(language, direction, query_key)` combinations. For paired effect uncertainty, a nonparametric bootstrap resamples 1,133 recorded `group_key` clusters (1,000 replicates, seed 20261124) and computes query-weighted paired Success@1 differences. These intervals are **descriptive, conditional on the development-selected configurations**; they do not correct for selection on the validation set or identify prospective generalization performance.

## Paired observed retrieval effects
| Comparison | Difference (pp) | Exploratory 95% cluster-bootstrap interval (pp) |
|---|---:|---:|
| Graph vs text E5 | +0.4091 | [−0.0478, +0.8366] |
| Rewired mean vs text E5 | +0.1203 | [−0.2869, +0.5365] |
| Direct alignment vs text E5 | +11.6486 | [+10.2360, +12.9336] |
| Direct alignment + character vs text E5 | +12.3225 | [+10.9182, +13.6912] |
| Character addition vs direct alignment | +0.6739 | [−0.1136, +1.5199] |

The evidence supports a strong *descriptive association* between alignment-based scoring and higher validation Success@1. It does **not** support describing the graph-only gain as definitively positive on the basis of these intervals. The marginal contribution of the character feature over the direct alignment score is also uncertain. Claiming that the graph causally produces the full 12.32-point difference would be incorrect: the largest score component is direct alignment and is different from the explicit graph-score feature.

## Active permutation diagnostic and protocol
The historical `permuted` method selected `graph_alpha=0.0`, making it exactly text-only E5 despite calculated shuffled graph features. The new diagnostic evaluates the permutation control with `graph_alpha=0.01`, identical to the active graph-only coefficient, with seed, scoring code and candidate pools held constant. The experiment is **post hoc on validation**, not a new confirmatory test, and its output must be labelled `permuted_active_diagnostic` distinct from frozen methods. No threshold or model is retuned from the diagnostic.

## Selective prediction implications
Validation thresholds were selected using the same validation labels. Previously verified results are: primary alignment+character policy accepted 1,737/4,155 (41.81%), with 71 observed accepted errors (4.09%); text E5 accepted 1,472/4,155 (35.43%), with 58 observed accepted errors (3.94%). These are potentially optimistically selected operating points and provide **no finite-sample prospective 10% guarantee**. Ga had zero acceptance under the selected policies. A group-aware paired coverage analysis would be useful but likewise descriptive.

## Suggested manuscript claims
- Supported: “In a post-development validation analysis, the aligned-direct-character configuration had 12.32 percentage points higher query-weighted Success@1 than text-only E5; an exploratory group-cluster bootstrap interval was 10.92 to 13.69 points.”
- Supported: “Graph-only scoring showed a 0.41-point point-estimate improvement with an interval spanning zero.”
- Supported: “Selective policy coverage was heterogeneous and zero for Ga in the observed validation setting.”
- Not supported: “The graph caused the entire alignment-enhanced gain”; “a permuted graph control confirmed graph semantics”; “GhaTrust guarantees accepted error <=10% on unseen data.”

**Submission requirement:** Full, active E5 permutation diagnostic and a fresh statistically independent calibration/evaluation split would strengthen the evidence substantially. These are pending and should not be represented as completed.
