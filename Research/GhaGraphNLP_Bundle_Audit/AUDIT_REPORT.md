# GhaGraphNLP Paper 1 — Preliminary artifact verification

Scope: inspection of the supplied ZIP and independent arithmetic aggregation of saved per-query metrics; not fresh neural inference or full source-to-result replication.

## Verified observations

- Source bundle: 291 ZIP entries, approximately 417 MB uncompressed.
- Hash validation: P1_03 62/62; P1_07 82/82; P1_08 115/115 manifest-listed present artifacts match SHA-256 (259/259).
- Recomputed macro tables from original query_metrics.csv are attached. Original text E5 macro Success@1 = 42.2634%.
- The saved P1_09 analysis and verified_host_results comparison tables agree numerically to within 1.2e-16; they are not byte-identical (one floating-point confidence-bound differs by approximately 1.11e-16). This is stored-output agreement, not a fresh randomization rerun.
- Twi original tokenizer unknown-token occurrences: E5=466; MiniLM=466; LaBSE=44. The manuscript narrative matches the underlying saved summary, though Table 12 omits MiniLM.

## Critical provenance gap

- Supplied P1_01 split manifest totals: {'test_candidate': 2248, 'train': 18542, 'validation': 2092}; its report identifies 12,302 grouping components.
- The later P1_03 / P1_07 / P1_08 results refer to 18,561 train, 2,078 validation, and 2,243 candidate-test pairs; revised grouping reportedly contains 12,229 components.
- The P1_01 records supplied in this bundle are therefore from an earlier splitting protocol and should NOT be treated as the final experiment split.
- Validation query IDs: earlier split=4,183; final E5 original run=4,155; ID intersection=4,123.
- The final grouping/split manifest and its checksummed gate are needed for a complete leakage and row-level relevance reconstruction.

## Still pending

- Independent regeneration of metrics directly from NPZ score matrices and correctly matched FINAL relevance sets.
- Fresh bootstrap and paired sign randomization using the original statistical code (or a verified equivalent).
- Code-level match of graph path implementation, plus additional rewiring runs if required.
- Linguistic review, public artifact accessibility/licensing, and defensible protected final evaluation.

## Included files

- recomputed_macro_from_query_metrics.csv
- recomputed_graph_macro.csv
- artifact_audit_summary.json

## Actions

1. Find the updated P1_01 split folder or manifest produced after punctuation-fingerprint grouping and referenced by the later split gate hash.
2. Supply P1_02 graph-construction source and P1_07 execution code if exact graph algorithm recreation is required.
3. Keep all original runs unchanged and do not compare later score matrices with earlier split relevance without matching IDs and version hashes.
