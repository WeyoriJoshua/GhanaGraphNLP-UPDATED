# GhaGraphNLP — P1_REV_00–01
Paper 1 only. This package audits historical artifacts, reconstructs conservative source records, checks multilingual overlap, prepares validation candidate/qrel manifests and implements a multi-positive evaluator. It does **not** train models, generate research scores, automatically reassign partitions, or score the historically exposed candidate-test set. The three-manuscript programme is unchanged outside Paper 1.

## 1. Windows PowerShell setup
Extract the ZIP, open PowerShell in the folder containing `scripts` and `configs`, then run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/make_smoke.py
.\.venv\Scripts\python.exe scripts/p1_rev00_01.py --config examples/clean/config.json --output outputs/smoke_clean
.\.venv\Scripts\python.exe scripts/p1_rev00_01.py --config examples/contaminated/config.json --output outputs/smoke_contaminated
```
Clean synthetic run should exit 0 with `PASS_BOUNDED`; contaminated run should exit 2 with `BLOCKED`. Synthetic texts are fabricated tokens, not language data; no scientific result can be inferred. Included `smoke_results` are build-time records; use fresh output directories on your machine. `--resume` reuses a completed result only when every recorded input/code hash and output hash matches; an interrupted identical run restarts the audit (not stage-level resume). Use a new folder after any config/input/code change.

## 2. Supply existing processed files
Copy the ORIGINAL Paper 1 processed `train.csv`, `validation.csv`, `candidate_test.csv` into `inputs/` (no new split). If they have different names, edit config paths. A single combined CSV is supported via one `sources` entry without `partition`, and an explicit partition column mapping. Mandatory input fields: unique pair ID, language, English text, local text and partition; original global group ID is strongly recommended. IDs must not contain `|`. Do not guess column names or language orientation. Inspect actual CSV headers with `Get-Content inputs/train.csv -TotalCount 1`. Language values must be Ewe/Fante/Ga/Kusaal/Twi (case insensitive); direction and partition labels must match documented mappings. `test` is interpreted as *historical* candidate_test. Use explicit source partition declarations only for verified separate partition files.

```powershell
Copy-Item configs/local.template.json configs/local.json
notepad configs/local.json
.\.venv\Scripts\python.exe scripts/p1_rev00_01.py --config configs/local.json --output outputs/p1_initial
```
The template expects `global_group_id`; set `group_id` to null only if genuinely unavailable and disclose that missing safeguard. Do not fabricate IDs or change expected counts to force a pass. All paths in configs are relative to the current working folder unless absolute. Initial run will intentionally be `BLOCKED` if semantic screening or adjudication is missing, even if no exact overlap is found. `COMPLETED` means execution finished, not scientific clearance. Historical evidence has its own gate; the included manuscript table defect keeps it blocked until source evidence resolves the table.

## 3. Optional raw source reconstruction (required before claiming independently verified provenance)
Copy original raw files to `inputs/raw/`, copy `configs/raw.template.json` to `configs/raw.json`, set actual paths, pinned upstream revisions and independently verified expected SHA-256 values. Twi orientation is reversed relative to the other four according to the manuscript. Verify raw columns before running. The utility reports conservative canonical set equality with the processed corpus, duplicate provenance, quarantined incomplete rows, and source hashes. It does not recreate historical IDs or partitions, infer licensing, or assert byte-identical upstream content from self-computed hashes alone.

```powershell
.\.venv\Scripts\python.exe scripts/reconstruct_raw.py --config configs/raw.json --output outputs/raw_audit
```

## 4. Historical query outputs
Do not copy manually transcribed macro values into query files. For each original run, copy the actual query-level CSV into `inputs/historical/`. In `configs/local.json`, add its method-specific mapping to `historical` using `examples/historical_mapping.json` as a template. Method keys: `lexical_em`, `binary_idf_graph`, `aggregate_table`, `direct_binary_idf`, `e5`, `labse`, `char_tfidf`, `minilm`, `e5_csls`. Explicitly map directions if historical labels differ. Each mapped file must contain only the named method's original 4,155 query records. The package checks exact task counts, duplicates, numerical validity and rounded macro S@1/MRR agreement. `AGGREGATE_MATCH_ONLY` is not a verified reproduction. Additional candidate/score/config provenance is required. Do not change original outputs; preserve complete archives separately.

## 5. Semantic screening
After first audit, use the generated `text_inventory.csv`. Keep it private. If a local multilingual E5 checkpoint at the reported revision is available, install the optional dependencies in a compatible environment (do not overwrite a working CUDA environment without checking compatibility). Supply the local checkpoint path; no automatic downloads.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-semantic.txt
.\.venv\Scripts\python.exe scripts/embed_screen.py --inventory outputs/p1_initial/text_inventory.csv --model-dir "C:\models\multilingual-e5-base" --revision d128750597153bb5987e10b1c3493a34e5a4502a --device cpu --output outputs/semantic
```
Set `semantic_embeddings` and `semantic_manifest` in `configs/local.json` to the generated NPZ and JSON. Run the audit into `outputs/p1_semantic`. Exact inventory/hash checks are enforced; checkpoint revision is user-supplied and must be independently verified. Alternatively supply compatible NPZ (`text_ids`, `embeddings`) plus manifest with `embedding_sha256`, `inventory_sha256`, `model_revision`. Character and semantic thresholds are provisional screening heuristics, not proof of linguistic duplication. The optional model embedding path was not executed here.

## 6. Adjudication and split decision
Use `near_duplicate_flags.csv` and the adjudication template. Each row requires flag ID, decision, reviewer ID and rationale. Do not automatically mark all flags negative. Add adjudications path to config, rerun into a new folder. Exact/fingerprint collisions are conservative automatic grouping constraints. Confirmed near duplicates join components. If groups cross partitions, retain original outputs as historical and prepare a new versioned split in the subsequent revision; this package does not silently move rows. Uncertain cases remain blocked. No semantic screening can certify absence of pretrained-model contamination.

## 7. Evaluation engine
The benchmark package will generate actual scores. This package expects a CSV `method,query_id,candidate_id,score` with contiguous method/query blocks, every candidate in the task exactly once, every query for each method, finite scores. IDs must match `validation_queries.csv` and `validation_candidates.csv`. It produces per-query, task and macro metrics (fractions). Stable lexical order of hashed candidate IDs breaks exact ties; expected uniform top-tie success is also reported.

```powershell
.\.venv\Scripts\python.exe scripts/evaluate.py --manifests outputs/p1_semantic --scores inputs/validation_scores.csv --output outputs/eval
```
By default the data gate must pass. `--allow-blocked-diagnostic` is available strictly for explicitly labelled exploratory troubleshooting. This does not authenticate training-only fitting or candidate score provenance. No protected scoring.

## 8. Return for verification
Zip the entire output folder from your local run and send it for audit (only if authorised to share source text). If sharing restrictions apply, send `PREFLIGHT_STATUS.json`, `dataset_audit.json`, `partition_counts.csv`, `historical_evidence_registry.csv`, `historical_audit_summary.json`, `manuscript_direction_audit.csv`, and redacted overlap reports. Do not upload private source text to public repositories.

```powershell
Compress-Archive -Path outputs/p1_initial -DestinationPath P1_REV00_01_initial_outputs.zip
```
Exit codes: 0 = bounded data gate pass; 2 = completed but blocked; 1 = execution error. Historical evidence remains a separate blocker. Data and model licensing, actual human review, independent execution, protected material, final inference and publication are NOT certified by this package.
