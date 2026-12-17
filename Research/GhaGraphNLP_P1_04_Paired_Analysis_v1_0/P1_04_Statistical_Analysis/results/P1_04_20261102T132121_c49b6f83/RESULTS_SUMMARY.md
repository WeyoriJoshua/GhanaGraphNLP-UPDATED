# Completed exploratory validation analysis

Input: supplied P1_03 v1.2 output, all 62 artifact checksums verified. 4,155 paired queries per method across 10 tasks and 1,133 global source groups. No training or candidate-test evaluation.

LaBSE minus character TF-IDF: macro Success@1 difference +10.05 percentage points; pointwise group-bootstrap 95% CI +8.10 to +12.15 points; two-sided group randomization p=0.0001 (Monte Carlo resolution), Holm-adjusted p=0.0012 across 12 comparisons. Not evidence of exactly zero probability or confirmatory test performance.

LaBSE minus MiniLM: +24.59 points; 95% CI +22.14 to +27.14. Ga has lowest Success@1 for all three methods. Language comparisons are descriptive and use different fixed candidate pools.

Resources are measured on the analysis host. They do not replace the prior Windows GPU measurements. See resource_environment.json and resource_phases.csv. Run the notebook locally only if local analysis measurements are desired; the statistical analysis is already completed here.
