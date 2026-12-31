# GhaGraphNLP Paper 3 — P3_06 Alignment-Aware Feasibility Pilot

**Status:** Software implemented and hash-based smoke-tested. The full pretrained-E5 experiment and independent linguistic judgments have **not** been performed in this package. This is a **feasibility pilot**, not a trained alignment-aware GNN, not an externally protected test and not evidence of superiority.

## Purpose and preservation of P3_05

P3_05 is frozen under `baseline_P3_05/`. `P3_06` never modifies these files. The dataset `inputs/train.csv` has SHA-256 `e66315039fe1ff897b4d0869aeb689fd649198cbbe8f69f6081eb5f3b84723e5` and matches P3_05's input hash. P3_05's best existing original-control means remain the historical development baselines: capacity MLP 50.8742%, R-GCN 50.7072%, GraphSAGE 50.7055%, gated R-GCN 50.3788%, and frozen E5 49.1924% macro Success@1. **Do not directly subtract P3_06 pilot scores from P3_05 scores:** P3_06 additionally excludes linguistic-review groups from fit and by default evaluates one held-out outer fold.

## Scientific experimental unit

Five English-to-local-language parallel corpora (Ewe, Fante, Ga, Kusaal, Twi), 18,561 pairs. `GroupKFold(n_splits=3)` replicates P3_05's group partitioning. P3_06 runs **outer fold 0** for exploratory feasibility by default. Within the outer training subset, 30 pairs per language (unique group IDs) are held out for *blind independent linguistic annotation*, and **all group-mates** are excluded from alignment fitting. The held-out retrieval evaluation is completely separate. No protected external test is accessed.

## Methods actually implemented

- Directional training-only **IBM-Model-1-style/no-NULL lexical EM**; this is **not** an exact `fast_align`, `SimAlign` or `awesome-align` implementation.
- Symmetrized *uncalibrated* lexical association = geometric mean of the two conditional posteriors; co-occurrence support and mutual top-k filter create bipartite English–target word edges.
- A **direct lexical projection** using the same retained edges is the principal equal-information baseline.
- A deterministic **three-cross-edge sparse diffusion** (approximately `W W^T W`, with row-normalization and top-k truncation) is the graph-operator feasibility treatment. **It is not a trained GNN.**
- Degree-preserving binary bipartite edge rewiring ×2, retaining global edge weight multiset but **not** weighted node strength.
- Paired rank-based retrieval with stable candidate-index ties: `frozen_e5`, `lexical_direct`, `lexical_graph3`, `e5_plus_direct`, `e5_plus_graph3`, and two rewired lexical/E5-fused controls. Predeclared `beta=0.10`; **no pilot test-label tuning**.
- Grouped resampling uncertainty, per-language/direction Success@1, MRR and Recall@10, artifact provenance, and score/count checks.
- Human-review material is **blind**. Predictions are generated into a *separate* file, intentionally not shown to annotators before judgments are frozen.

## Windows instructions

Activate the existing Python 3.11 environment, enter the extracted `GhaGraphNLP_P3_06_Alignment_Feasibility` directory, then:

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\RUN_SMOKE.ps1"
```

Hash-backend smoke scores are **non-scientific**. For pretrained-E5 exploratory pilot:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\RUN_FULL.ps1"
```

**Recommended:** Reuse P3_05's previously encoded E5 vectors by specifying its cache directory; dataset content and model identity are verified before reuse.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\RUN_FULL.ps1" `
  -P305Cache "C:\Users\Admin\OneDrive\Desktop\PhD\GhaAdaptiveGraph_P3_05_Gate_Reload_Fix_v2_COMPLETE\GhaAdaptiveGraph_P3_05_gatefix_v2\outputs\p3_05_e5_cache"
```

If that example path differs from your actual P3_05 folder, update it. Without `-P305Cache`, P3_06 creates its own `outputs/p3_06_e5_cache` after downloading/loading E5 through `sentence-transformers`. CUDA E5 uses your configured PyTorch installation.

### Resume and output

The P3_06 runner creates `P3_06_CONFIG.json`, `P3_05_FROZEN_EVIDENCE.json`, `RUN_REGISTER.csv`, `FINAL_STATUS.json`, and `outer_00/` outputs. Rerun the **same command** to resume. Completed fold files and configuration hashes are checked. To change the dataset, tokenization, beta, vocabulary, or code, use a **new output path**.

Important files in `outer_00/`: `task_metrics.csv`, `macro_success1.csv`, `query_metrics.csv.gz`, `paired_group_bootstrap.csv`, `estimated_alignment_edges.csv`, `alignment_graph_diagnostics.csv`, `partition_manifest.csv`, `linguistic_review_BLIND_template.csv`, and **`linguistic_review_predictions_SEPARATE.csv`**.

### Review process

1. Supply `linguistic_review_BLIND_template.csv` to **two independent reviewers per language**; have them fill `reviewer_id`, `sure_links`, `possible_links`, `linguistic_notes`. A token link is zero-based `sourceIndex-targetIndex`, e.g. `0-1 2-2`. `possible_links` may include uncertain correspondences; every sure link is implicitly possible.
2. Save both sets of judgments combined as CSV without duplicate `(pair_id, reviewer_id)` combinations. Do **not** expose predictions during annotation.
3. Run:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\RUN_VALIDATE.ps1" `
  -CompletedAnnotations ".\completed_two_reviewer_alignment_labels.csv"
```

4. Review `human_alignment_scoring/REVIEW_STATUS.json` and the per-reviewer and agreement CSV files; adjudicate disagreements with an independent fluent arbiter. The code **does not fabricate human labels or declare validation complete**.

## Evidence gate and interpretation

P3_06 is a **pilot**: quantify edge coverage and error types, confirm basic human alignment quality, and check whether graph diffusion adds value over **direct lexical projection using the exact same evidence**. Early-stop if alignment quality or graph-specific utility is weak. If it passes, design a separate preregistered **trainable alignment-aware GNN** study with full outer folds, matched lexical controls and protected evaluation. Do not treat this three-step diffusion pilot as already proving neural message-passing novelty.

## Research limitations

Words use the **same first-12 whitespace-token convention** as P3_05. Punctuation, morphological affixes, multiword units, tone/diacritics and word segmentation can be incorrect, especially in the Ghanaian languages. IBM1 omits NULL alignments and word order. `W W^T W` can favor hubs. Graph rewire preserves binary degrees and the global weight distribution, not weighted degrees. The score is uncalibrated and does not quantify linguistic truth. Independent language-expert review is mandatory. Reusing current corpus for annotation requires validating rights/consent and redistribution permissions. Pilot query-bootstrap intervals are conditional on the development corpus and fold.

## References

- Och & Ney (2003), *A Systematic Comparison of Various Statistical Alignment Models*, https://aclanthology.org/J03-1002/
- Dyer, Chahuneau & Smith (2013), *A Simple, Fast, and Effective Reparameterization of IBM Model 2*, https://aclanthology.org/N13-1073/
- Jalili Sabet et al. (2020), *SimAlign*, https://aclanthology.org/2020.findings-emnlp.147/
- Dou & Neubig (2021), *Word Alignment by Fine-tuning Embeddings on Parallel Corpora*, https://aclanthology.org/2021.eacl-main.181/
- Gyamfi et al. (2026), *GhanaNLP Parallel Corpora*, https://arxiv.org/abs/2603.13793 (context, **not** proof this file is a particular licensed release).
