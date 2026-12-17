# GhaGraphReliance P2_03a — executed findings

**Status:** diagnostic group-cross-fitted validation experiment; **not** independent test or training-derived OOF.

## Overall model comparisons

|    alpha | method               |   macro_success |   pooled_success |   changed_fraction |   beneficial_activated |   harmful_activated |
|---------:|:---------------------|----------------:|-----------------:|-------------------:|-----------------------:|--------------------:|
| 0.005000 | always_fuse          |        0.423416 |         0.361733 |           1.000000 |                     63 |                  70 |
| 0.005000 | always_text          |        0.422634 |         0.363418 |           0.000000 |                      0 |                   0 |
| 0.005000 | graph_aware_selector |        0.432327 |         0.370878 |           0.486402 |                     53 |                  22 |
| 0.005000 | text_only_selector   |        0.429362 |         0.368231 |           0.475090 |                     47 |                  27 |
| 0.020000 | always_fuse          |        0.309223 |         0.262816 |           1.000000 |                    123 |                 541 |
| 0.020000 | always_text          |        0.422634 |         0.363418 |           0.000000 |                      0 |                   0 |
| 0.020000 | graph_aware_selector |        0.420754 |         0.361974 |           0.208664 |                      9 |                  15 |
| 0.020000 | text_only_selector   |        0.421745 |         0.362214 |           0.068592 |                      3 |                   8 |

## Descriptive grouped intervals (percentage points)

|   alpha | comparison                       |   difference_pp |   ci95_low_pp |   ci95_high_pp |
|--------:|:---------------------------------|----------------:|--------------:|---------------:|
|  0.0050 | Text-only selector − E5          |          0.6728 |        0.2319 |         1.1695 |
|  0.0050 | Graph-aware selector − E5        |          0.9693 |        0.4976 |         1.4787 |
|  0.0050 | Always fusion − E5               |          0.0782 |       -0.5104 |         0.6675 |
|  0.0050 | Graph-aware − text-only selector |          0.2965 |        0.0557 |         0.5424 |
|  0.0200 | Text-only selector − E5          |         -0.0889 |       -0.2011 |         0.0134 |
|  0.0200 | Graph-aware selector − E5        |         -0.1880 |       -0.4408 |         0.0455 |
|  0.0200 | Always fusion − E5               |        -11.3411 |      -12.9217 |        -9.6953 |
|  0.0200 | Graph-aware − text-only selector |         -0.0991 |       -0.3473 |         0.1384 |

**Fold integrity:** 10 model-setting folds; all group overlaps zero; 4,155 out-of-fold queries per fusion setting; original graph unchanged.

## Interpretation

- For alpha 0.005, graph-aware cross-fitted selection performs above the E5 text-only baseline and above a capacity-matched text-only selector within these *historically inspected validation queries*.
- The improvement cannot be cited as a confirmatory test or as evidence of a train-derived independent selector: the fusion weights and feature ideas reflect earlier inspections of this validation data. The apparent positive grouped intervals also do not correct this researcher degrees-of-freedom problem.
- Alpha 0.020 is substantially harmful when always activated; neither selector demonstrates consistent benefit at this larger weight.
- Preserved negative results and group-specific effects are essential to report.
- The next stage is true grouped nested OOF on the 18,561 source-training pairs, requiring fresh per-fold candidate scores and graph rebuilding.