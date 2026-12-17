# GhaGraphReliance matched-supervision lexical comparator (revision P2_M1)

## Scientific purpose
Close the most important P2 reviewer gap: compare the original paired-sentence translation graph plus character TF-IDF against a **non-graph IBM1-style bilingual lexicon trained on the same fold-specific parallel data**.

This is a *new exploratory revision experiment*. It does not replace or silently change P2_06, and is not a protected test. Do not cite new E5 performance until the full pretrained-E5 run completes.

## Core controls
The original P2_06 implementation is copied from the completed artifact and extended only by two methods:
- `aligned_direct`: frozen multilingual E5 + a row-normalized *direct* bilingual lexical projection learned with five EM iterations.
- `aligned_direct_char`: frozen E5 + the same direct bilingual projection + the original training-only character TF-IDF.
The original `graph`, `lexical`, `graph_lexical`, rewired and permuted controls remain in the new runner, ensuring all methods share the same outer folds, candidates, encoder and inner-fold selection.

Lexical alignment is constructed with the exact P3_07 transparency convention: maximum 12 whitespace tokens; train-fold top 2,000 tokens per language; minimum support 2; symmetrized directional IBM1-style conditional weights; minimum link score .025; mutual top 6 links. It is *not linguistic gold*. It uses the same paired-sentence training supervision as the graph, not externally collected bilingual information.

Scores are row-normalized by the exact `normalized_scores` function originally used for graph and char lexical scores. Inner α and β are optimized on 2 grouped development folds within each of the 3 grouped outer folds, using the same grid as P2_06. For `aligned_direct`, α multiplies the new lexical score (not the graph score); for `aligned_direct_char`, α multiplies direct alignment, β multiplies character TF-IDF.

## How to run
From this extracted package folder, on Windows PowerShell:

```powershell
python -m pip install -r requirements.txt
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\RUN_SMOKE.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\RUN_FULL.ps1
```

Run full with RTX GPU device `cuda` or supply `-Device "cpu"` if necessary. Full E5 runs compute scores for every method under the same evaluation specification. The smoke test uses a hash encoder and only two languages and **must never be reported as a scientific E5 result**.

## Outputs
`outputs/p2_matched_full_e5/` contains `RUN_STATUS.json`, `query_metrics.csv`, `task_metrics.csv`, `inner_weight_selection.csv`, `paired_bootstrap.csv`, `fold_integrity.csv` and `rewiring_integrity.csv`. A successful run must report `COMPLETED_EXPLORATORY_E5` and 10 complete language-direction tasks.

**Primary post hoc contrast:** `graph_lexical_success` minus `aligned_direct_char_success`. Use group-aware paired intervals and report query-level help/harm, per-language direction, and retrieval costs. Do not treat the current +0.5531 pp advantage over character TF-IDF as proof of graph necessity until this comparator is evaluated.

## Test record
Smoke execution using 70 selected pairs in Ewe and Fante, 3 outer + 2 inner folds, hash encoder: PASSED (non-scientific). Full pretrained E5: NOT RUN.
