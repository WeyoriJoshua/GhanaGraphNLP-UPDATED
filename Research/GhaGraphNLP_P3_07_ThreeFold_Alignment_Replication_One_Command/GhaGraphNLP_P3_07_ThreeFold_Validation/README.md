# GhaGraphNLP Paper 3 — P3_07: Three-Fold Alignment Replication

**Version:** P3_07 v1.0 · **Study type:** leakage-controlled computational *development* replication · **Current status:** software tests passed; full pretrained-E5 3-fold experiment not executed in this delivered package; human annotation pending.

## What is provided

- Exact 18,561-pair corpus and immutable snapshots of completed P3_05 / P3_06 evidence.
- **Exactly the same 150 blinded review sentences from P3_06** (30/language). Their 148 overlap groups contain **452 corpus pairs**, excluded from **all P3_07 model training, tuning and outer evaluation**. This leaves 18,109 computational pairs.
- Three group-disjoint outer folds; one group-disjoint inner fit/tune split **inside each outer-training fold**.
- Training-only IBM1-style estimated bilingual lexical links, direct sparse lexical projection, three-cross-edge diffusion, and two degree-preserving bipartite rewired controls.
- Inner-selected **method-specific fusion weights**, plus fixed beta=0.10 sensitivity and *matched-beta* operator/topology comparisons.
- Frozen multilingual-E5 (or **hash-backend smoke test only**), Success@1/MRR/Recall@10, group bootstrap, per-language/direction scores, reproducible outputs, checksums and fold resume.
- Separate blind annotation template and hidden model predictions, with human review evaluator.

This is **not** a trained GNN, a protected external test, or proof of graph superiority.

## First run — Windows PowerShell

From the extracted `GhaGraphNLP_P3_07_ThreeFold_Validation` directory, activate Python 3.11 environment with working PyTorch/CUDA if using full E5:

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\RUN_PREFLIGHT.ps1"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\RUN_SMOKE.ps1"
```

All smoke metrics are NONRESEARCH hash-embedding software checks. Do **not** cite them as P3_07 performance.

For complete E5 development replication:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\RUN_FULL.ps1"
```

**Faster: reuse P3_06's pretrained embeddings** (recommended if the cached folder exists). Pass the exact folder containing `metadata.json`, `query.npy` and `passage.npy` (not the entire P3_06 outputs directory):

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File ".\RUN_FULL.ps1" `
  -P306Cache "C:\path\to\P3_06\outputs\p3_06_e5_cache"
```

The runner checks the original P3_06 content signature, model name, E5 prefixes, unique-text count, vector shapes and finiteness. It refuses incompatible caches. If none is given, it computes and locally caches E5 vectors using `sentence-transformers`; the model may need to download. CUDA E5 requires compatible PyTorch.

The launcher performs this same group-disjoint preflight automatically before accessing E5.

The new outputs are written to `outputs\p3_07_threefold_e5\`. **Neither P3_05 nor P3_06 historical files are modified.** Restart with the exact same command after an interruption; successfully verified fold outputs are reused.

## Outputs to upload for independent audit

Compress `outputs\p3_07_threefold_e5` (or select):

- `FINAL_STATUS.json`, `P3_07_CONFIG.json`, `RUN_REGISTER.csv`;
- `three_fold_macro_metrics.csv`, `per_language_macro.csv`, `per_fold_macro.csv`, `per_task_pooled.csv`;
- `paired_group_bootstrap.csv`, `all_query_metrics.csv.gz`, `all_task_metrics.csv`;
- all `outer_00/01/02/inner_beta_selection.csv`, `inner_beta_task_scores.csv`, `partition_manifest.csv`, `alignment_graph_diagnostics.csv`, `rewiring_diagnostics.csv` and `COMPLETED.json`.

You may initially omit E5 `.npy` cache files. **Do not upload reviewer names or completed annotations publicly** without permission; reviewer materials are a separate private workflow.

## Human validation (parallel, NOT required to execute computational stage)

1. Give **only** `review/P3_06_150_BLIND_review.csv` to independent reviewers. There are 30 sentence pairs per language; request 2 qualified reviewers for each language. Each reviewer fills their own copy (zero-based `i-j` links in `sure_links`, `possible_links`, plus `reviewer_id` and notes). Do not provide predicted alignments.
2. Combine completed reviewer copies as rows in a single CSV; do not invent labels. Preserve the `pair_id` exactly.
3. After the full E5 run, privately score annotations against predictions from one fold using:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\RUN_VALIDATE.ps1" `
  -CompletedAnnotations ".\completed_two_reviewer_alignment_labels.csv" -Fold 0
```

4. Review `outputs\p3_07_threefold_e5\human_review_scoring_outer_00\REVIEW_STATUS.json`; report inter-reviewer agreement, per-language precision/recall/AER, adjudicate disagreements. **Human validation is not automatically completed by a successful computational run.**

## Critical interpretation rules

- **P3_07 candidate sets differ from P3_05 and P3_06**: the 452 review-group members are excluded globally; P3_07 also tunes fusion weight only within outer-training groups. Never interpret arithmetic differences between historical percentages as matched improvements.
- All three folds are partitions of the **same dataset**; they do not constitute three independently collected corpora.
- Main primary comparison: tuned `e5_plus_direct` vs tuned `e5_plus_graph3` within P3_07. Independent benefit of graph structure additionally requires `e5_plus_graph3` to beat both `e5_plus_rewired_*_matched_graphbeta` controls. Equal-beta `e5_plus_graph3_matched_directbeta` is also reported.
- `--beta-grid` selection maximizes equal-language/direction Success@1 on *inner* validation only. The untouched outer fold has **no role** in hyperparameter choice.
- Graph rewiring preserves binary row/column degree and global weight distribution, **not weighted node strengths**.
- Grouped bootstrap intervals are exploratory and conditional on a fixed corpus and fold-trained operators; do not treat them as protected-test confirmation.
- Alignments are provisional co-occurrence-trained IBM1-style hypotheses, **not** certified translation links.

See `RESEARCH_PROTOCOL.md`, `REVIEWER_HANDOFF.md`, and `QA_REPORT.md` for full methods, acceptance criteria, and test records.

## Full-data zero-GPU preflight

`RUN_PREFLIGHT.ps1` checks all three complete-fold assignments, human review exclusions, exact English/target overlaps and baseline file hashes without loading E5 or computing alignment scores. It writes `outputs/p3_07_preflight/PREFLIGHT_STATUS.json`, `fold_counts.csv` and `partition_manifest.csv.gz`. A separately preserved example is stored under `examples/full_preflight/`. The full launcher invokes the same preflight automatically before E5.

## Scientific changes from the one-fold P3_06 pilot

See `CHANGE_REPORT.md`; the earlier baseline reports are preserved, reviewer samples are fixed, nested development tuning is added, and the new three-fold candidate pools differ from P3_06 by design.
