# P1_01 split proposal — 2 November 2026

Status: provisional design, not an untouched/frozen benchmark. No model fitting, embeddings, predictions or retrieval evaluation occurred.

## Evidence and input identity
The included P1_00 reference-run gate verifies all ten of its listed artifacts. It was executed on Linux. The included Windows audit_report/gate pair matches by report SHA-256. The eight derived CSVs available here match their hashes in the Windows gate: prepared pairs, overlap groups, duplicate membership, raw records, quarantine, cleaning ledger, extra-field review and ambiguity review. The Windows source_manifest.json was not supplied, so that particular artifact is not independently verified. The main input bundle uses the complete internally matched reference run; it does not pretend that reference source_manifest is the Windows file. P1_01 validates this complete bundle on each execution.

To run against your own Windows outputs instead, point input_run in configs/p1_01.json to the COMPLETE P1_00 run folder. Do not mix artifacts or copy only a gate into another run folder.

## Units and split rule
22,882 derived pairs connect English sentence keys to target sentence keys scoped by language. Keys apply NFC, whitespace collapse and case folding. A connected component is indivisible. This prevents a repeated English pivot from appearing in different partitions across languages, and repeated target text from crossing partitions within its language. Components are recomputed and checked against P1_00 outputs; pair IDs are verified from content.

Each group is assigned once by SHA-256(seed, group ID) mapped uniformly into [0,1). Prespecified seed: 20261102. Intervals: train [0,.8), validation [.8,.9), test_candidate [.9,1). Actual counts fluctuate; this is NOT exact stratification. Per-language fraction deviations above 0.03 are reported; no seed search or tuning against model results is performed. Assignments depend only on the input content, rule and seed, not Python hash randomization or row order.

## Retrieval contract
Two directions per language: English to local and local to English. Queries and candidates are unique exact normalized strings within language/direction/partition. Full candidate pools are used independently for each language and partition. Query/candidate IDs are content based and distinct from row IDs. Each observed source pair supplies relevance 1; multiple observed positives are retained. Additional Fante translations and comments are not promoted automatically. Missing links do not imply genuine semantic nonrelevance.

Future evaluation should compute Recall@1/5/10 as the proportion of queries with at least one observed relevant candidate in top-k, MRR from first observed relevant rank, and nDCG@10 against observed binary relevance. Average within language/direction first; report both directions and an equal-weight language macro result. Deterministic ties use candidate ID. Candidate pool size and observed-positive multiplicity must accompany every result. Statistics should resample independent overlap groups, not duplicated rows; training-seed uncertainty is separate. These metric specifications are a proposal, not results or an implementation of evaluation.

## Leakage findings and limitations
Twelve checks cover three partition comparisons for overlap group, global English key, target-language key and pair ID. Zero overlap in these checks does not certify semantic independence. A punctuation/symbol-folded exact screen flags cross-partition variants; it is a limited diagnostic, not comprehensive near-duplicate detection. No automatic punctuation stripping is applied to the corpus. Similar topics, paraphrases, document/author/domain overlap and cross-script confusables can remain.

The current snapshot was already used in historical development. A new seed cannot erase inspection or training exposure. Inventory old split IDs, predictions, logs and checkpoints. Label reused data as retrospective/development evidence; establish an independently collected or genuinely unexposed external holdout for a prospective claim when possible. New test text has not been withheld from this downloadable package. Neither technical access control nor test blinding is implemented here.

## Graph and training boundary
For a future inductive primary experiment, learn vocabulary statistics, lexical edges, graph parameters and any trainable text representation on training data only. Validation may select hyperparameters without updating training graph statistics. Held-out translation edges and labels must not participate in message passing, graph pretraining or test-time feature construction. Query/candidate text availability at inference must be declared. An explicitly transductive variant, if investigated, needs its own permitted-information contract and separate results. P1_01 creates no graph and authorizes no training.

## Freeze prerequisites
Review the 38 punctuation-screen collision groups, settle how equivalent strings constrain grouping, inventory historical exposure, confirm observed-relevance policy and extra-field handling, resolve source/licence limitations, and version the final contract before benchmark use. If adjudication changes grouping, create a new version and report that the split changed. Do not silently relabel current test_candidate as untouched test. No claim of methodological novelty follows merely from this infrastructure.
