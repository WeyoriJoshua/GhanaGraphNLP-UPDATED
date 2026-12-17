# P3_05 research protocol — preregistration-style developmental plan

**Working title:** GhaAdaptiveGraph: Does Relational Topology or Trainable Capacity Explain Bilingual Retrieval Gains?

## Primary research questions

**RQ1, topology:** In matched grouped folds, does the authentic typed training graph improve retrieval relative to no edges, removal of cross-lingual edges, and exact typed-degree-preserving rewiring? Primary contrast: R-GCN original minus R-GCN no_edges. Secondary: original minus rewires, aggregated separately by rewire replicate, and original minus cross_removed.

**RQ2, capacity:** Does a relation-specific graph learner improve upon the graph-free CapacityMLP with equal trainable parameter count, same token-vocabulary exposure, text backbone, training pairs, optimization hyperparameters and steps? Primary contrast: R-GCN original minus CapacityMLP original. CapacityMLP uses four active width×width matrices without neighbor messages; parameter-count matching does not imply identical optimization geometry.

**RQ3, gate:** Does a learned gate improve upon a separately trained fixed-half R-GCN and ungated R-GCN? Primary: learned Gated R-GCN minus ungated R-GCN; secondary: learned minus retrained fixed-half. Post-training forced-open, half, and off are **diagnostics only**. No mechanistic attribution can be claimed from a post-hoc gate flip in isolation.

## Models

Frozen `intfloat/multilingual-e5-base` with E5 query/passage prefixes, frozen E5 plus trainable GraphSAGE, R-GCN, Gated R-GCN, fixed-half R-GCN, and CapacityMLP. All trainable branches receive E5 representations and train-fold-only language-scoped token vocabulary. R-GCN and CapacityMLP have exactly the same trainable tensor shapes. Gated R-GCN adds a small learned affine gate; parameter count difference is disclosed. All trainable branches use matched gradient steps and hyperparameters.

## Graph constraints

Graph is built strictly from outer-training bilingual pairs. Relation 0: within English sentence-window token co-occurrence, reciprocal directed edges. Relation 1: within target-language sentence-window co-occurrence, reciprocal directed edges. Relations 2/3: paired cross-lingual co-occurrence directions for sentence pairs, reciprocal relations. These are **not word alignments**. Vocabulary OOV policy is zero. No evaluation pair translation edge is added.

Typed double-edge switching preserves binary degrees and the above reciprocities, checks duplicates/self-loops, logs the fraction of changed edge identities and number of accepted swaps, and must have at least one successful swap. Independent switching seeds are used for each replicate and fold. The operator ignores edge frequency weights, and weighted degree preservation is not claimed.

## Training and evaluation

- Three fixed independent initializations: 20261113, 20261114, 20261115.
- Five structural configurations per seed: original, typed_rewired rep 0, typed_rewired rep 1, cross_removed, no_edges.
- Three deterministic outer `GroupKFold` splits by overlap group, two integrity-check-only inner folds (no nested optimization claim).
- Matched E5, width 64, six epochs, at most 16 batches/epoch, AdamW at 0.0003, batch 128 and same pair order per model/fold/seed across structural controls.
- All ten retrieval tasks: English ↔ Ewe, Fante, Ga, Kusaal and Twi; each task's candidates are the observed outer-fold target side. The protocol uses row-paired qrels, and one observed positive per query.
- Main metric: equal-task macro Success@1, with MRR and Recall@10 secondary. Never use a corrupted/nonfinite ranking or silently impute a failed run.
- Three-seed distribution reported as descriptive mean and SD; group-bootstrap intervals (300 reps, seeded) computed from **matched query IDs within each seed**. Do not pool seeds as independent linguistic samples or use a bootstrap CI as a substitute for model-seed uncertainty.

## Gate-specific diagnosis

The same canonical ranking routine evaluates saved model inference, freshly reloaded learned-gate inference, and forced-gate diagnostic variants. Missing or differing learned-gate top-1 results fail the fold before marking completion. The learned gate activation is reported by language/direction and binned to inspect whether large/small gate values correlate with improvements/regressions. Descriptive association does not prove adaptive filtering of linguistic noise.

## Interpreting outcomes

The proposed evidence-gated novelty is supported only if learned gating consistently improves on retrained ungated and fixed-half variants **and** authentic graph conditions contribute beyond both rewired/no-edge and CapacityMLP controls. If graph topology adds negligible value, present that negative outcome and reconsider a new alignment-aware model as an explicitly new subsequent study, not as a changed implementation of the current result. No protected test or human expert judgments are available in P3_05.

## Exact explicit Python command (PowerShell)

```powershell
python scripts\run_p3_05.py `
  --train inputs\train.csv `
  --output outputs\p3_05_full_gatefix_v2 `
  --cache-dir outputs\p3_05_e5_cache `
  --backend e5 `
  --model intfloat/multilingual-e5-base `
  --device cuda `
  --seeds 20261113,20261114,20261115 `
  --controls original,typed_rewired,cross_removed,no_edges `
  --rewire-replicates 2 `
  --outer-folds 3 `
  --inner-folds 2 `
  --models capacity_mlp,sage,rgcn,gated_rgcn,fixedhalf_rgcn `
  --epochs 6 `
  --train-max-batches 16 `
  --batch-size 128 `
  --encoder-batch 32 `
  --max-vocab 6000 `
  --max-tokens 12 `
  --width 64 `
  --lr 0.0003 `
  --bootstrap 300
```
