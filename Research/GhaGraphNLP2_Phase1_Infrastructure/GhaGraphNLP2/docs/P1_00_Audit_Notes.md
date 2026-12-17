# GhaGraphNLP 2.0 — first milestone

The doctoral sequence supplied by Joshua is GhaGraphNLP-Bench → GhaGraphReliance → GhaAdaptiveGraph → GhaTrust → GhaRoute. Detailed scientific claims and paper boundaries await the Master Research Blueprint. Names alone do not establish novelty.

## Available evidence and limits
Six historical Paper 1 notebooks were inspected as JSON/source, without executing their code. The source manifest preserves their SHA-256 values. No raw CSV datasets, Master Research Blueprint, or separate project-instruction document were available in the resolved project folder. This is an infrastructure delivery and implementation audit, not a completed empirical dataset audit. The older phase 2–4 notebooks identified in conversation history have not yet been audited.

The historical pipeline names five expected raw sources: en_ewe.csv, en_fante.csv, en_ga.csv, en_kusaal.csv and en_twi.csv. It uses a Windows project path. Earlier versions install or replace packages; later versions include an option to clean output directories. The clean pipeline locks Fante/Twi to target and conditionally selects between target/language for Ewe/Ga/Kusaal. These are historical implementation decisions, not proof about currently unseen raw files. All new mappings start unconfirmed.

## Reconstruction decisions
1. Separate the new project from historical files; never execute historical notebooks during an audit.
2. Standard-library audit, no package installation, GPU dependency, embedding extraction or model training.
3. Read full raw CSV files with explicit encoding/delimiter, strict record-width checks and header validation. Never silently skip malformed rows, infer a field swap, overwrite inputs, strip diacritics or delete examples.
4. Record source hashes, provenance, permissions, schema profiles, deterministic raw review samples, Unicode anomalies, duplicate multiplicity and translation ambiguity.
5. Hash-bind human schema/alignment review to each source. Schema diversity cannot establish language identity or translation correctness. A competent speaker must review the selected columns and alignments; this notebook does not statistically certify translation quality.
6. Identify connected groups using shared English pivots and within-language target reuse. These groups constrain future splitting; they are not a completed split. Exact-string grouping cannot detect all paraphrase, document, author, domain or near-duplicate leakage. Metadata and further audits are required before benchmark release.
7. Preserve every audit run. FOUNDATIONAL_CHECKS_PASSED only means this implemented contract passed. training_authorized remains false because split design, graph construction boundaries and benchmark validation remain separate milestones.

## Blocking decisions
Provide and hash the blueprint/instruction documents; identify original dataset release, source, licence and permission evidence; inspect raw columns and set mappings; conduct documented source-bound review; adjudicate duplicates and translation multiplicity under a versioned policy. Do not change data to force a green gate. An authenticated provenance statement still requires verification of the underlying licence and evidence.

## Next milestone
Run P1_00 on local original CSVs, resolve failures with explicit evidence and versioned derived data, then design benchmark units, multi-reference relevance sets and leakage-safe splits. Retain legitimate translation multiplicity rather than treating all alternatives as annotation errors. Graph-derived features and edges must subsequently respect the declared transductive/inductive protocol.
