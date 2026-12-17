# GhaGraphNLP P1_04 v1.1

1. Extract the entire package into a new folder.
2. Open notebooks/P1_04_Paired_Comparisons_and_Language_Analysis.ipynb.
3. Select your existing Python environment with numpy, pandas and psutil.
4. Run All. SOURCE defaults to the included verified baseline ZIP. No Windows path changes are needed.
5. If several eligible runs are listed, set RUN_INDEX to the desired printed index and rerun the configuration and execution cells.

Accepted sources: package directory, artifacts directory, exact baseline run, graph profiling folder (redirected to sibling p1_03), or ZIP. Old TF-IDF-only runs are skipped with an explanation. Checksums of every recorded input artifact are verified before analysis. No baseline inference rerun is needed.

One run records CPU analysis timing and sampled process RAM with its results. Historical encoder GPU costs remain historical; this stage does not load models. Energy, FLOPs and GPU utilization are unavailable. Failure preserves resource records and does not produce a success gate.

Statistics remain exploratory validation analyses: global group bootstrap, paired group sign randomization, Holm adjustment over 12 comparisons. See analysis_report.json for assumptions. No candidate-test evaluation or model training.

Included reference results are measured on the analysis host, not your Windows laptop. Local execution creates a separate output directory. Upload that new P1_04 output folder as a ZIP for review.

Tests: python -m unittest discover -s tests
