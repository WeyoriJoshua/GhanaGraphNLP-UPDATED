# P4_04 — Exploratory Group-Aware Risk-Controlled Abstention

Status: COMPLETED_EXPLORATORY_P4_04; 296,640 input rows, 74,160 analyzed rows.

## Method

For each method × language × direction, train a strict score-margin acceptance threshold on two outer folds and evaluate on the third. No evaluation labels are used in threshold selection. Search a finite margin grid; apply Bonferroni-adjusted one-sided Clopper–Pearson upper bounds to the share of accepted groups containing any accepted-query error. Maximize calibration coverage subject to the bound, or abstain on all queries if none pass. Report actual held-out group error and query error separately.

## Macro summary

| method              |   target_group_risk |   macro_coverage |   macro_query_risk |   macro_group_risk |   tasks |   total_accepted |   total_queries |   tasks_no_accept |
|:--------------------|--------------------:|-----------------:|-------------------:|-------------------:|--------:|-----------------:|----------------:|------------------:|
| aligned_direct_char |                0.05 |          0.39612 |            0.02045 |            0.01939 |      10 |            11952 |           37080 |                 2 |
| aligned_direct_char |                0.1  |          0.47842 |            0.04709 |            0.0468  |      10 |            14800 |           37080 |                 1 |
| aligned_direct_char |                0.15 |          0.54383 |            0.09953 |            0.0983  |      10 |            16877 |           37080 |                 1 |
| aligned_direct_char |                0.2  |          0.59089 |            0.11604 |            0.1152  |      10 |            18489 |           37080 |                 0 |
| text                |                0.05 |          0.30857 |            0.02001 |            0.01982 |      10 |             9377 |           37080 |                 4 |
| text                |                0.1  |          0.37176 |            0.04825 |            0.04806 |      10 |            11299 |           37080 |                 4 |
| text                |                0.15 |          0.43034 |            0.08403 |            0.08351 |      10 |            13072 |           37080 |                 2 |
| text                |                0.2  |          0.47314 |            0.12013 |            0.1193  |      10 |            14383 |           37080 |                 2 |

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
