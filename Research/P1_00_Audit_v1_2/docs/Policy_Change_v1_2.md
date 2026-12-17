# P1_00 v1.2 — documented decision, 1 November 2026

The user authorized relying on documented publisher validation rather than repeating every annotation. This changes the technical preparation gate, not the governing requirement for expert review before benchmark release. Never claim independent linguistic validation was performed.

Evidence checked 1 November 2026:
- https://arxiv.org/abs/2603.13793v2 — GhanaNLP Parallel Corpora, Adu Gyamfi et al., revised 30 March 2026. Describes human professional translation and annotation at corpus level. Reports 41,513 pairs, unlike this 22,964-record snapshot. No per-record certification is inferred.
- https://huggingface.co/datasets/Ghana-NLP/EWE_ENGLISH_PARALLEL_TEXT — visible examples match inspected uploaded examples; its card describes professional translation. Licence type and breakdown are N/A, although prose describes attribution, noncommercial and share-alike terms. An exact licence identifier remains unresolved. Card counts and language-direction examples are inconsistent with the downloaded file, so schema mapping uses actual records.
- https://huggingface.co/datasets/Ghana-NLP/TWI_ENGLISH_PARALLEL_TEXT — visible examples confirm the uploaded Twi direction: text is Twi and label English.
Other repository pages were not accessible through the research browser during this verification. Their URLs in the manifest are candidate origins from the user download workflow, not cryptographically verified upstream identities. No download date, release revision or licence is invented.

Policies implemented:
1. Original files remain byte-identical, checked against the fresh snapshot hashes.
2. Missing either side: quarantine with full raw values and extras, do not fill automatically.
3. Exact duplicate pairs after NFC/whitespace normalization: merge only in a derived view, retain every source member. Case folding is for overlap grouping only, not deduplication.
4. Remove only U+009D, as a documented technical cleanup. Retain before/after text. No spelling, translation, apostrophe or diacritic substitutions.
5. Preserve all extra fields; they do not become accepted alternate translations automatically. Some quarantined records may be recoverable after expert assessment.
6. Retain nonidentical ambiguous pairs as observed links; they are not automatically certified multi-positive ground truth. Review queue and overlap groups constrain future benchmark design. Blank rows are excluded before grouping.
7. Stable raw IDs use source-file hash plus logical CSV record. Pair IDs use language plus normalized English/target content, avoiding reliance on repeated publisher IDs.

Gate meanings:
PASS_WITH_DOCUMENTED_EXCLUSIONS: supplied sources matched hashes, parsed correctly, and the derived view satisfies implemented technical checks.
BLOCKED release: provenance/licence, alternative-field adjudication, linguistic evidence and benchmark protocol remain unresolved.
training_authorized is always false in this stage.

Prepared pairs are a provisional technical research view, not a validated benchmark release. Changes to raw source bytes force a new snapshot and review.
