# GhaGraphReliance P2_06 — consolidated final **development** experiment

**Do not describe this as an independent protected final test.** This package completes the currently planned *development* controls, not the still-pending new held-out collection and independent human linguistic review.

## What is inside

- `scripts/run_p2_06.py`: complete, one-command nested grouped evaluation.
- `scripts/p2_04_reference.py`: reusable, unmodified fold labels, frozen multilingual E5 encoder, original graph-path operator, resource monitor.
- `scripts/p2_05_reference.py`: reusable P2_05 degree-preserving rewiring and paired grouped bootstrap; its standalone old pipeline is **not** invoked.
- `inputs/train.csv`: 18,561 original Paper 1 *training* bilingual pairs, used read-only.
- `inputs/previous_p2_05_query_metrics.csv`: previously executed P2_05 outcomes, used **only** for a read-only reproducibility audit. Never used to tune P2_06.
- `outputs/smoke_two_languages`: executed non-E5 smoke test, automatically identified as `SMOKE_TEST_NOT_E5`.

## Installation on Windows / PowerShell

Extract ZIP, open PowerShell in `GhaGraphReliance_P2_06_Final_Development` and activate your existing working virtual environment (or create a fresh Python 3.11 virtual environment).

```powershell
python -m pip install -r requirements.txt
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

If CUDA is not available, solve the CUDA-enabled PyTorch installation first or deliberately choose `--device cpu`; do not assume GPU operation.

## **One command: full five-language E5 development experiment**

```powershell
python scripts\run_p2_06.py `
  --train inputs\train.csv `
  --previous inputs\previous_p2_05_query_metrics.csv `
  --output outputs\all_five_e5 `
  --backend e5 `
  --model intfloat/multilingual-e5-base `
  --device cuda `
  --outer-folds 3 `
  --inner-folds 2 `
  --rewires 5 `
  --graph-alphas 0,0.003,0.01,0.03,0.06 `
  --lexical-betas 0,0.003,0.01,0.03,0.06 `
  --batch-size 32 `
  --chunk-size 48 `
  --bootstrap 1500
```

To **quickly check the package** first (optional; this does **not** produce E5 findings):

```powershell
python scripts\run_p2_06.py `
  --output outputs\smoke_local `
  --backend hash-smoke `
  --languages Ewe,Ga `
  --max-pairs-per-language 45 `
  --outer-folds 3 --inner-folds 2 --rewires 3 `
  --graph-alphas 0,0.003,0.01 `
  --lexical-betas 0,0.003,0.01 --bootstrap 50
```

## Core methods and isolation

- Same SHA-based **global English-overlap-group** partition function as P2_04/05; outer (3) and inner (2) disjoint folds.
- Frozen multilingual E5-base encoder, separate `query:` and `passage:` prefixes; representations cached for speed, independently of labels. Source pair relevance is never used to train E5.
- Original Paper 1 graph rebuilt from **only fold-train pairs**; no held-out translation edges.
- Five **individual** randomized degree-preserving rewiring replicates with distinct recorded seeds. Each is evaluated separately, and their mean graph **score matrix** is also evaluated for continuity with P2_05. Finite random controls cannot establish Markov-chain mixing.
- Inductive lexical TF-IDF (character 3–5 grams): vocabulary and IDF fitted on **fold-train source + target text only**. Evaluation candidates are **transformed**, not used in `fit`.
- Score-permuted and E5-only controls.
- Graph + inductive lexical joint fusion; graph and lexical coefficients searched over a predefined nonnegative grid.
- All method-specific coefficient selection is based on **inner-fold query accuracy only**. Ties resolved toward smaller summed weights. Outer-fold labels are never consulted in weight selection.
- Macro Success@1 weighted equally across the ten language-direction tasks, MRR and Recall@10. Grouped paired resampling for exploratory 95% intervals and Holm-adjusted **descriptive bootstrap tails** (not protected-test p-values).
- Read-only P2_05 audit checks counts, duplicate task/query keys and summary reproduction; **does not** supply train labels or scores to P2_06.

## Output files

- `RUN_STATUS.json`: completion or traceback, model identity, selected settings, macro outcomes.
- `PREFLIGHT.json` / `PREVIOUS_P2_05_AUDIT.json`: input provenance and archived result checks.
- `fold_integrity.csv`: group disjointness counts and per-fold selected coefficients.
- `inner_weight_selection.csv`: all inner-fold grid scores and selected coefficients.
- `rewiring_integrity.csv`: seed/accepted swaps and degree-preservation checks for each replicate, each fold and direction.
- `query_metrics.csv`: new outer-fold E5 and control retrieval outcomes (including individual rewirings).
- `task_metrics.csv` / `language_summary.csv`: retrieval comparison tables.
- `paired_bootstrap.csv`: paired effect sizes, group resampling intervals, descriptive multiplicity assessment.
- `resource_phases.csv`: phase-level time and process RSS, **not** GPU board memory or energy.
- `FINAL_DEVELOPMENT_REPORT.md`: machine-generated study report and interpretation limits.

## Required scientific caveats

1. **Exploratory development only.** Earlier analyses informed method design and grids; this is not an unseen final test. Neither historically inspected Paper 1 validation nor candidate-test is used here.
2. **Publisher-observed relevance** may not establish linguistic equivalence; independent review is still outstanding.
3. **Lexical vs graph improvements are not assumed.** Graph may not surpass the inductive lexical baseline or graph+lexical hybrid.
4. **Different candidate pools:** fold-level retrieval scores are not directly comparable with the original Paper 1 validation split scores.
5. **No claim of final model performance:** a genuinely new or institutionally approved protected test and review/provenance/licensing checks remain necessary before confirmatory publication claims.

## Artifact handling

Never overwrite the original Paper 1 project or previous P2_01–P2_05 packages. The script reads original inputs and writes only under `--output`.
