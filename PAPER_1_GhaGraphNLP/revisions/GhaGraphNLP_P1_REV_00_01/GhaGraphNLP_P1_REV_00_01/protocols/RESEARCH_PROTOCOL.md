# Paper 1 — GhaGraphNLP | P1_REV_00–01
**Status:** draft protocol for author approval; all original corpus material is development-exposed. No protected evaluation or human linguistic assessment is performed by this package.

## Scientific scope
Paper 1 is a traceable graph-structured bilingual retrieval resource, not a claim of graph algorithm superiority. Preserve original source and experiments. The 22,882 retained pairs, 18,561 training pairs, 2,078 validation pairs and 2,243 candidate-test pairs are historical manuscript counts, not independently verified by this package. The historical candidate-test population is audit-only; no scoring, tuning or candidate construction for it is allowed here.

## Stages and completion criteria
| Stage | Question / hypothesis | Intervention / controls | Outcome and decision |
|---|---|---|---|
| REV00-A | Do table entries and reported summaries agree with saved evidence? | Recompute differences as labelled; recompute per-task macro from mapped original query outcomes | Mismatch blocks reporting; aggregate match is not independent model reproduction |
| REV00-B | Are source files and processed records traceable? | Explicit language mappings; source hashes; conservative reconstruction; preserve original source row membership | Exact canonical set match and independently authenticated provenance; discrepancies require adjudication |
| REV01-A | Do historical splits share exact or confirmed near-duplicate evidence? | Connected groups spanning English globally and local identities by language; punctuation and digit fingerprints; optional document IDs; original groups | Cross-partition component blocks reuse; never auto-resplit; unresolved near matches block data gate |
| REV01-B | Does evaluation respect multiple observed positives and stable candidate identity? | Canonical-text deduplication per task; preserve all observed links; stable hash IDs; full candidate scores | Unit tests and complete score matrix; any missing IDs or non-finite values block evaluation |
| REV01-C | Are rankings sensitive to ties? | Stable IDs and expected uniform top-tie success | Report deterministic and tie-adjusted S@1; do not select favourable ordering |

## Preprocessing
NFC and whitespace normalisation; remove only U+009D as explicitly documented in manuscript. NFKC/casefold and punctuation/digit fingerprints are audit-only. These rules are proposed and must not be represented as identical to original implementation. Digit fingerprints replace each decimal digit by 0, and punctuation is removed rather than replaced. Missing group/document identifiers weaken the audit. No corpus text is claimed linguistically corrected.

Character screening uses 3–5-gram TF-IDF fitted on historical training texts within language scope, threshold 0.90, minimum 20 characters. Semantic screen uses external frozen vectors with explicit inventory and checkpoint hashes; threshold 0.95 is a provisional heuristic. Only within-language and global English comparisons are screened; short and lexically unrelated paraphrases may be missed. Neither threshold is validated, so review samples should cover below-threshold pairs before threshold selection for a future benchmark. Character vectors with no vocabulary support are logged. Reviewers mark flags confirmed_overlap / not_overlap / uncertain and record reasons; confirmed overlaps unite components. This is not automated linguistic ground truth. Confirmed cross-partition groups require a new versioned split manifest and fresh experiments. No split reassignment occurs in REV00–01.

## Relevance and claims
Validation candidate manifests recover publisher-observed pair identity only. Each unique canonical source and target is indexed per task. Observed positives are merged, never inferred from model predictions. Evaluation scores must be generated using fold-permitted fitting in the later benchmark package. The evaluator checks score completeness but cannot establish fitting provenance. Existing candidate-test records are previously accessed and cannot be relabelled as independent. Data rights and qualified human review are separate release gates.

## Subsequent experiments (not implemented here)
REV02: graph-path and flattened equivalence; count/binary × IDF; random expectation, direct overlap, TF-IDF, LaBSE, MiniLM, E5, CSLS, aligned table, lexical EM, graph and rewired controls on matched validation pools. Fit lexical weights exclusively on train. Freeze encoder revision/prefix. Historical vs reconstructed runs remain separate.
REV03: 250-pair independent corpus audit (50/language, two reviewers) and pilot 250 queries (25/task) with model-blinded top-candidate adjudication. Record inclusion probabilities, independent judgments and adjudication. Primary relevance-interaction contrast Psi = (graph-human minus lexical-human) minus (graph-publisher minus lexical-publisher). Preselect principal graph and lexical methods before reviewing results; assess both directions, no assumed reversal.
REV04: matched candidate size, hard distractors, perturbation robustness, external evaluation, efficiency. Test same candidate draws across methods; meaning-changing perturbations are diagnostics not semantic ground truth. Prospective claims require independent authorised material, custodian and freeze.
REV05: statistical synthesis and independent execution. Confirm licensing and annotation ethics; archive only permitted artifacts.
