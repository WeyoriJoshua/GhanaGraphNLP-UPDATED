# P4_04 — Exploratory Group-Aware Risk-Controlled Abstention

Status: COMPLETED_EXPLORATORY_P4_04; 296,640 input rows, 296,640 analyzed rows.

## Method

For each method × language × direction, train a strict score-margin acceptance threshold on two outer folds and evaluate on the third. No evaluation labels are used in threshold selection. Search a finite margin grid; apply Bonferroni-adjusted one-sided Clopper–Pearson upper bounds to the share of accepted groups containing any accepted-query error. Maximize calibration coverage subject to the bound, or abstain on all queries if none pass. Report actual held-out group error and query error separately.

## Macro summary

| method              |   target_group_risk |   macro_coverage |   macro_query_risk |   macro_group_risk |   tasks |   total_accepted |   total_queries |   tasks_no_accept |
|:--------------------|--------------------:|-----------------:|-------------------:|-------------------:|--------:|-----------------:|----------------:|------------------:|
| aligned_direct      |                0.05 |          0.38519 |            0.02604 |            0.02602 |      10 |            11708 |           37080 |                 3 |
| aligned_direct      |                0.1  |          0.48144 |            0.05861 |            0.05811 |      10 |            14969 |           37080 |                 0 |
| aligned_direct      |                0.15 |          0.53847 |            0.09819 |            0.09688 |      10 |            16788 |           37080 |                 0 |
| aligned_direct      |                0.2  |          0.58876 |            0.14094 |            0.14064 |      10 |            18465 |           37080 |                 0 |
| aligned_direct_char |                0.05 |          0.42315 |            0.02333 |            0.02282 |      10 |            12959 |           37080 |                 1 |
| aligned_direct_char |                0.1  |          0.5082  |            0.06339 |            0.06135 |      10 |            15909 |           37080 |                 0 |
| aligned_direct_char |                0.15 |          0.56882 |            0.10123 |            0.10027 |      10 |            17837 |           37080 |                 0 |
| aligned_direct_char |                0.2  |          0.62103 |            0.14488 |            0.14417 |      10 |            19578 |           37080 |                 0 |
| graph               |                0.05 |          0.33297 |            0.02561 |            0.02543 |      10 |            10097 |           37080 |                 4 |
| graph               |                0.1  |          0.4076  |            0.05254 |            0.05146 |      10 |            12478 |           37080 |                 1 |
| graph               |                0.15 |          0.46027 |            0.08437 |            0.08291 |      10 |            14137 |           37080 |                 0 |
| graph               |                0.2  |          0.50179 |            0.11998 |            0.11856 |      10 |            15513 |           37080 |                 0 |
| graph_lexical       |                0.05 |          0.34576 |            0.02157 |            0.02138 |      10 |            10551 |           37080 |                 3 |
| graph_lexical       |                0.1  |          0.42931 |            0.05635 |            0.05622 |      10 |            13218 |           37080 |                 1 |
| graph_lexical       |                0.15 |          0.4818  |            0.09265 |            0.09212 |      10 |            14959 |           37080 |                 0 |
| graph_lexical       |                0.2  |          0.52488 |            0.13153 |            0.12729 |      10 |            16326 |           37080 |                 0 |
| lexical             |                0.05 |          0.33925 |            0.02195 |            0.0218  |      10 |            10279 |           37080 |                 3 |
| lexical             |                0.1  |          0.42266 |            0.05597 |            0.05583 |      10 |            13012 |           37080 |                 1 |
| lexical             |                0.15 |          0.47582 |            0.09173 |            0.09137 |      10 |            14779 |           37080 |                 0 |
| lexical             |                0.2  |          0.51967 |            0.13465 |            0.13183 |      10 |            16184 |           37080 |                 0 |
| permuted            |                0.05 |          0.32549 |            0.02632 |            0.02621 |      10 |             9879 |           37080 |                 4 |
| permuted            |                0.1  |          0.40081 |            0.05028 |            0.04865 |      10 |            12263 |           37080 |                 1 |
| permuted            |                0.15 |          0.45175 |            0.08085 |            0.07975 |      10 |            13878 |           37080 |                 0 |
| permuted            |                0.2  |          0.49338 |            0.12153 |            0.1213  |      10 |            15251 |           37080 |                 0 |
| rewired_mean        |                0.05 |          0.32626 |            0.02757 |            0.02725 |      10 |             9904 |           37080 |                 4 |
| rewired_mean        |                0.1  |          0.40104 |            0.05045 |            0.04996 |      10 |            12242 |           37080 |                 1 |
| rewired_mean        |                0.15 |          0.45383 |            0.08616 |            0.08401 |      10 |            13938 |           37080 |                 0 |
| rewired_mean        |                0.2  |          0.49907 |            0.1265  |            0.12503 |      10 |            15422 |           37080 |                 0 |
| text                |                0.05 |          0.32559 |            0.02596 |            0.02584 |      10 |             9884 |           37080 |                 4 |
| text                |                0.1  |          0.39894 |            0.05127 |            0.05034 |      10 |            12188 |           37080 |                 1 |
| text                |                0.15 |          0.45264 |            0.08158 |            0.08053 |      10 |            13905 |           37080 |                 0 |
| text                |                0.2  |          0.49328 |            0.12044 |            0.12033 |      10 |            15249 |           37080 |                 0 |

## Limitations

- Historical model selection uses these development folds; results remain exploratory
- Group-level any-error risk differs from query-level conditional error risk
- Thresholds are specific to language and retrieval direction; candidate pools can shift
- Missing accepted cases means undefined conditional risk, not zero
- No evidence of exchangeability under real-world distribution shift
- Clopper–Pearson nominal coverage assumes suitable independent group-level observations; this development evaluation alone does not establish that assumption.
- The group-any-error criterion may be much stricter than the conditional per-query error target.
- Multiple methods, tasks, and target risks are exploratory comparisons, not a single simultaneous family-wise claim.
- Bootstrap confidence intervals describe evaluation uncertainty and do not validate the calibration selection guarantee.
