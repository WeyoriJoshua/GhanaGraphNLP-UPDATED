# P1_REV01D — Embedding geometry and below-threshold calibration pilot

Copy `p1_rev01d_geometry.py` into `scripts/` in your existing P1_REV_00_01 directory. Run from the project root using the existing NumPy environment. No encoder execution or GPU installation required.

```powershell
.\.venv\Scripts\python.exe scripts/p1_rev01d_geometry.py `
    --inventory outputs/p1_semantic_audit/text_inventory.csv `
    --embeddings outputs/p1_semantic_embeddings/semantic_embeddings.npz `
    --manifest outputs/p1_semantic_embeddings/semantic_manifest.json `
    --output outputs/p1_rev01d_geometry
```

The output directory must not exist. If interrupted, retain incomplete outputs and choose a fresh directory. Input hashes are checked before execution. All six scopes must have at least two training texts and single-partition identities. No automatic partition changes or candidate-test retrieval evaluation.

Outputs: exact eligible cross-partition threshold counts (subject to floating-point rounding), approximate cosine quantiles (0.001 bins), eligible cross-partition nearest-neighbour quantiles, training-only centroid concentration and centered covariance effective rank, separate short-text excluded-pair count, and a probability-based annotation pilot (up to ten pairs per scope per below-threshold band plus ten per scope from short-excluded pairs). Sampling is uniform without replacement within each scope/band across all three partition comparisons. Reviewer A/B files hide partition and score; coordinator files must remain private. Use the same independent qualified reviewers and annotation rules as REV01C, adjudicating disagreements. This pilot cannot certify threshold recall or exhaustive disjointness. Do not combine it with REV01C by unweighted pooling; use recorded sampling probabilities, account for overlapping character flags and pair dependencies, and report uncertain labels separately. All results are descriptive and historical, not protected test outcomes.

Smoke test: synthetic 24-vector input covering six scopes, with six short validation texts. Exact eligible cross-partition denominator of 12 verified, output generation successful. Real embedding archive remains on the workstation, so real execution is outstanding.
