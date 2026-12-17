# GhaGraphReliance — P2_05 Structural Attribution and Robustness

**This is a real, reproducible analysis package.** Two distinct outputs are provided:

- `outputs/audit/`: **executed** independent paired audit of 37,080 *uploaded E5 query outcomes*, with 1,500 grouped bootstrap replications.
- `outputs/smoke/`: **executed code-path check** using 36 Ewe training pairs, hash-based text representations, two outer folds and two inner folds. **NOT E5; NOT publishable experimental evidence.**
- **Full five-language structural E5 run:** code supplied; **not yet executed** as of packaging. It needs the pretrained model weights (downloaded to your Windows laptop), and its negative controls require fresh candidate-level scores.

## One-command complete run (Windows PowerShell)

Extract to a new folder, navigate to `GhaGraphReliance_P2_05_Consolidated`, and activate the project `.venv` already used for the previous E5 experiment, or create a new venv.

```powershell
python -m pip install -r requirements.txt
python -c "import torch; print('CUDA available:',torch.cuda.is_available())"
python scripts\run_p2_05.py `
  --mode all `
  --train inputs\train.csv `
  --previous inputs\previous_e5_oof.csv `
  --output outputs\full_five_language `
  --backend e5 `
  --model intfloat/multilingual-e5-base `
  --device cuda `
  --outer-folds 3 `
  --inner-folds 2 `
  --alphas 0,0.001,0.003,0.005,0.01 `
  --rewires 3 `
  --batch-size 32 `
  --bootstrap 1500
```

The package includes the original Paper 1 TRAIN-only source corpus and the previously uploaded E5 query-level outcomes; neither is modified. Do not run using the candidate-test partition.

**Faster existing-E5-output audit, with no GPU:**

```powershell
python scripts\run_p2_05.py --mode audit --output outputs\audit_only --bootstrap 1500
```

**Small executable smoke test, not E5:**

```powershell
python scripts\run_p2_05.py --mode structural --backend hash-smoke --device cpu --languages Ewe --max-pairs-per-language 36 --outer-folds 2 --inner-folds 2 --rewires 1 --bootstrap 25 --output outputs\smoke_check
```

## Scientific design

For each **outer group-separated fold**, the script generates two **inner group-separated folds** using only outer-training data. It reconstructs the original graph-path operator separately from each fold's training pairs. Graphs never contain the held-out fold's bilingual translation links. Every inner run computes candidate-level E5 scores, original graph scores, and the following controls using exactly the same candidate pools:

1. **Original graph**, with only within-training-fold bilingual edges;
2. **Degree-preserving rewired translations**, three independent rewires (average of their score matrices) with source and target degrees verified;
3. **Per-query permuted graph scores**, preserving the marginal score distribution but breaking candidate association;
4. **Direct lexical character 3–5 gram TF-IDF**, no translation edges, fitted label-free to query/candidate strings;
5. **Graph ablated**, equivalent to E5 alone.

It selects one fusion coefficient from the specified grid **separately for each control** using only inner training-derived held-out queries. It then scores the untouched outer fold using these coefficients. The E5 encoder is frozen; E5 embeddings are cached **in memory within the process** by the exact `(query/passage role, text)` key. No pretrained weight updates occur.

**Important:** The controls are useful diagnostics but not identical in representational capacity. A rewire control tests the specific translation links; the direct lexical control tests a non-graph alternative. Their difference does not automatically identify a causal graph mechanism. The fixed-fold protocol avoids direct tuning on the outer queries, but the researcher's prior choice of models/features/alpha-grid was informed by earlier exploratory findings; this is **not a protected confirmatory test**.

## Output files

- `PIPELINE_STATUS.json`: run status and parameters, including failure traceback if relevant.
- `audit/AUDIT_STATUS.json`, `audit/task_summary.csv`, `audit/paired_bootstrap.csv`: independent audit of the previously uploaded E5 outcomes.
- `preflight.json`, `fold_integrity.csv`: provenance and outer group overlap verification.
- `inner_alpha_selection.csv`: every inner-fold macro performance candidate and chosen grid weights.
- `rewiring_checks.csv`: edge counts, accepted swaps, invariant degrees.
- `structural_query_metrics.csv`: out-of-fold candidate-level control outcomes.
- `task_metrics.csv`, `language_summary.csv`: fold-aggregated descriptive results.
- `paired_group_bootstrap.csv`: grouped paired intervals for key contrasts; *not confirmation of statistical significance*.
- `STRUCTURAL_STATUS.json`: final status and limitations.
- `resource_phases.csv`: elapsed time and sampled Python-process RSS by phase.

## Known limits and reproduction caveats

- The earlier E5 run output includes only per-query outcomes and features, **not complete candidate-level score arrays**. Therefore the 37,080-query audit can run immediately, but rewired graph comparison **necessarily recomputes fold-level candidate scores**. It cannot be truthfully inferred from the CSV summary alone.
- The previous E5 evaluation used `alpha=0.005`, previously chosen on inspected validation data. This stage attempts nested alpha selection, but does not retroactively make any prior decisions fully confirmatory.
- Bootstrap data are clustered by recorded `group_key`; when a query maps to multiple overlap group IDs, the concatenated key follows the original E5 experiment's recorded grouping convention. This is a limitation for any potentially overlapping composite groups and should be addressed in final sensitivity analyses.
- E5 is `intfloat/multilingual-e5-base` with prefixes `query:` and `passage:`. No cross-fold model fitting, because the encoder is frozen.
- The lexical comparison is label-free transductive (unlabeled evaluation candidate strings are available); no held-out relevance is used to fit it.
- No independent human relevance verification, licensed public release, or untouched prospective test is claimed.
- No rerun of the previous trained utility selectors is needed: the structural question is whether the **observed fixed fusion gain** survives graph perturbation and matched controls.
- `hash-smoke` and capped sample sizes are only installation / code path checks, **never scientific evidence**.

## Requirements and hardware

Python 3.11; NumPy, SciPy, pandas, scikit-learn, `sentence-transformers`, and `psutil`; CUDA-enabled PyTorch installation from the official PyTorch instructions. RTX 3060 with 6 GiB VRAM is suitable for the frozen E5 encoder with batch size 32, but process memory and runtime depend on fold-specific candidate score matrices and may require batch-size reduction. No energy/FLOP measurement is claimed.
