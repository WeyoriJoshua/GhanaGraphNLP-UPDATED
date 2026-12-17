# P2_REV_02A — candidate-level score cache prototype

Development-only. Hash-smoke is plumbing QA, NEVER retrieval evidence. Do not access protected data.

From the revision directory, with the existing virtual environment active, extract this package (not the historical archive). Run:

```powershell
python P2_REV_02A_engine\score_engine.py "New folder.zip" --output outputs\P2_REV_02A_smoke
python P2_REV_02A_engine\verify_cache.py outputs\P2_REV_02A_smoke --output P2_REV_02A_local_verification.json
```

Dependencies: numpy, pandas, scipy, scikit-learn. Install only if missing. Reference smoke versions are in REFERENCE_SMOKE_CONFIG.json. This stage does not require GPU or model download.

Run the first command again with identical arguments to exercise task-level cache resume. Completed task caches are rehashed; an interrupted task is rebuilt. A configuration mismatch or altered cached chunk fails closed. Use a fresh output directory for a changed configuration. Keep the original archive intact. Local environment differences may change floating-point behavior; do not assume byte-identical cache artifacts across platforms.

## Score schema

Each nested split/language/direction directory includes inventory.json (ordered hashed query/candidate identifiers, groups, observed positive indices and training pair-ID digest), chunk_*.npz (float32 scores), COMPLETE.json (chunk and inventory hashes, numerical and rewiring receipts). E = dense raw cosine; G = historical graph score row-minmax; F = flattened graph score row-minmax; G_raw/F_raw = pre-minmax graph scores; C = character TF-IDF row-minmax; D = same-supervision IBM1-style direct score row-minmax; Wdiff = archived pruned diffusion score row-minmax; RW = separate historical rewired score matrices; P = within-query score permutation. Candidate text order is the historical lexicographic order. No score fusion tuning is performed. Do not use outer labels for tuning. Cache includes observed relevance indices for future evaluation, not a protected-data access barrier.

## Next-stage caveats

Historical sources are included unchanged and checked against verified hashes. The full E5 option is implemented but not executed here, requires a verified exact checkpoint commit (--revision), installed torch/sentence-transformers/transformers/huggingface-hub and appropriate device. No full run is authorized by this smoke test; establish revision/environment lock and full-cache storage budget first. The historical encoder revision is unknown. The matched-W diffusion uses the archived normalization and pruning, not a pure single-factor graph-storage comparison. Only original binary graph rewiring is materialized in this prototype (default two replicas for QA); weighted nulls, full perturbation registry, tuning and statistical evaluation remain future stages. Flattening raw-score tolerance is 1e-7; normalized errors and example fused top-one changes are reported, not a proof of all-ranking equivalence. Full-scale flattening memory/time remains untested. Reference smoke uses 346 pairs in 151 groups. Output verifier checks saved files and recorded rewire receipts, not an independent re-execution of the complete operator.
