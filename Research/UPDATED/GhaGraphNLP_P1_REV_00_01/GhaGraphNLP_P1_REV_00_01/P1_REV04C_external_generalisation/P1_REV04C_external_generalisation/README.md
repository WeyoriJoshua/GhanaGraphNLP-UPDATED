# P1_REV_04C — External generalisation (diagnostic)

Run from the existing P1_REV_00_01 project root, using the existing .venv. This package is independent of the annotation package. It bundles the unchanged P1_REV02A, P1_REV02C and core helpers, verified against the P1_REV04AB execution manifest. Do not copy only the main script: keep its helpers beside it. No raw corpus text or pretrained model files are bundled.

## Scientific protocol
- Original training: 18,561 pairs, original verified SHA-256. Reference for overlap screening: all 35,212 scope-specific unique text entries from all 22,882 original pairs, including the historical candidate-test partition. The latter is never scored for retrieval.
- Nsanku and FLORES+ are separate corpora. No pooled headline macro across the two. No external fitting, parameter tuning or supervised adaptation. Reconstruct original lexical operators from training only, including 20 EM iterations. Shared-token cosine uses the union of tokens solely as a coordinate system, with no estimated corpus weights. CSLS is transductive (k=10, capped by population size), recalculated for each cohort.
- Reuse exact pinned E5, LaBSE, MiniLM checkpoints and verify files against prior manifests. E5 uses `query: ` prefix for both sides, max length 512, as in the internal benchmark. LaBSE and MiniLM use their original settings. Default CUDA; no silent CPU fallback. Existing local cached snapshots required.
- Publisher-observed multi-positive qrels, deduplicated exact query and candidate texts, deterministic hash-ID tie breaking and tie-adjusted S@1 from existing evaluator. ID tie-breaking is arbitrary; compare tie-adjusted scores especially for OOV and all-zero scores.
- Group external rows by shared normalized English text across languages, same-scope local identity, and source document (FLORES URL, Nsanku provided reference document if available). A flagged row excludes its whole external group. Identical bilingual rows collapse into the same relevance relationship. The source document grouping is conservative and may exclude many otherwise useful rows.
- Primary diagnostic cohort `exact_screened` excludes all groups with identity, punctuation-normalized or digit-masked fingerprint hits against original same-scope texts. Conservative sensitivity cohort additionally excludes any group with cosine >= .95, character cosine >= .90, short text (<20 chars) or zero character features. Character TF-IDF fitted on original training only, screening all text lengths (different from initial internal min-length screening). E5 screening uses existing reference embeddings and reports maxima, nearest IDs and counts rather than exporting millions of pair flags. Neither cohort is certified independent; thresholds are heuristics, and Ga/Kusaal may be disproportionately removed. Empty/one-candidate tasks are explicitly skipped and incomplete macro coverage flagged. Do not compare macro values across different task sets as if matched.
- Group bootstrap (1,000 replications, seed 20261208) for four paired S@1 contrasts, separately within dataset/cohort. Conditional on training, current candidate pool, fixed scores and available group metadata. CSLS score dependence and shared candidate pools are not fully modeled by the bootstrap. Intervals suppressed if <10 groups or <90% valid replicates. Exploratory, unadjusted intervals; not evidence of confirmatory significance. Generalisation gaps compare same directions but different query populations and inventory sizes, not paired changes or causal domain effects. E5 geometry reports query-level scope/task statistics, not a matched-size replication of original training geometry.
- All results `COMPLETED_DIAGNOSTIC_ONLY`; human leakage review and external pretraining exposure remain unresolved. No guarantee of true unseen data, semantic disjointness, or licence clearance from the code. Original and external corpora should remain local, subject to rights. Do not publish raw text or embedding/score artifacts without permission.

## Source provenance and prerequisites
FLORES+: https://huggingface.co/datasets/openlanguagedata/flores_plus . Gated. Sign in, accept terms, create a read token and log in locally (`hf auth login` or `huggingface_hub.login()`), do not share the token. The script resolves the exact dataset commit on acquisition (optional `--revision` to repeat a previous commit), selects English, Ewe and Akuapem Twi devtest JSONL files by repository metadata, checks ISO codes, local Glottocodes, split, matched IDs, source URLs and 1,012 records each. Twi variety may differ from training; treat as variety/domain shift and verify original Twi variety. The repository may change schema; stop on mismatches, do not guess.
Nsanku: https://github.com/GhanaNLP/nsanku . Biblical translations; README has no explicit underlying data licence. Document actual permission before acquiring text. Metadata discovery is safe to run first; source CSV paths and schemas not independently confirmed here. Only original `input/` CSV files allowed, no generated translation outputs. Confirm column semantics and language variety from source documentation or publisher before normalizing, not just by column name. No automatic assumption of 300 records/language. Preserve actual counts. If permission is unavailable, report Nsanku unavailable and proceed only with FLORES+; do not silently substitute another source.

## Windows PowerShell
Extract ZIP into the main project; keep all files together. From project root:
```powershell
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
$found = @(Get-ChildItem -Path '.\P1_REV04C_external_generalisation' -Recurse -File -Filter 'p1_rev04c.py')
if ($found.Count -ne 1) { throw 'Expected exactly one P1_REV04C runner. Check extraction.' }
$runner = $found[0].FullName
& $python $runner self-test
if ($LASTEXITCODE -ne 0) { throw 'Self-test failed' }
```
All commands below assume $python and $runner are assigned in the same session. Output directories must be fresh; preserve previous failures and use a new name. Dependencies: existing numpy, scipy, scikit-learn, torch CUDA, sentence-transformers, huggingface-hub. Do not reinstall torch.

### FLORES+ (start here)
```powershell
& $python -c "import torch; print(torch.cuda.is_available()); assert torch.cuda.is_available()"
& $python -c "from huggingface_hub import login; login()"
& $python $runner acquire-flores --accept-terms --output outputs/p1_rev04c_flores_source
& $python $runner audit --source outputs/p1_rev04c_flores_source --output outputs/p1_rev04c_flores_audit --device cuda --allow-blocked-diagnostic
Get-Content outputs/p1_rev04c_flores_audit/STATUS.json
Import-Csv outputs/p1_rev04c_flores_audit/audit_summary.csv | Format-Table -AutoSize
```
Stop here for inspection of counts before retrieval. If either command fails, do not continue. Keep all local outputs.
```powershell
& $python $runner evaluate --source outputs/p1_rev04c_flores_audit --output outputs/p1_rev04c_flores_eval --device cuda --allow-blocked-diagnostic
Get-Content outputs/p1_rev04c_flores_eval/STATUS.json
```
### Nsanku (metadata discovery first)
```powershell
& $python $runner discover-nsanku --output outputs/p1_rev04c_nsanku_discovery
Get-Content outputs/p1_rev04c_nsanku_discovery/nsanku_mapping.json
```
After actual permission has been obtained, edit discovery/nsanku_mapping.json with permission_note and correct original input paths for all five languages. `acquire-nsanku` downloads these pinned files and emits headers.json (column names/counts). It does not guess column mapping. Then edit the downloaded `mapping.json` with english_column, local_column, variety, and optional id_column/document_column. Use original verse/document identifiers where available, never assume a generated model translation is gold. If no id column, original CSV row number is retained; document dependence may be underestimated.
```powershell
& $python $runner acquire-nsanku --mapping outputs/p1_rev04c_nsanku_discovery/nsanku_mapping.json --output outputs/p1_rev04c_nsanku_raw
Get-Content outputs/p1_rev04c_nsanku_raw/headers.json
notepad outputs/p1_rev04c_nsanku_raw/mapping.json
& $python $runner normalize-nsanku --source outputs/p1_rev04c_nsanku_raw --mapping outputs/p1_rev04c_nsanku_raw/mapping.json --output outputs/p1_rev04c_nsanku_source
& $python $runner audit --source outputs/p1_rev04c_nsanku_source --output outputs/p1_rev04c_nsanku_audit --device cuda --allow-blocked-diagnostic
Import-Csv outputs/p1_rev04c_nsanku_audit/audit_summary.csv | Format-Table -AutoSize
```
Review audit before retrieval. If licence and alignment are not confirmed, stop. Otherwise run:
```powershell
& $python $runner evaluate --source outputs/p1_rev04c_nsanku_audit --output outputs/p1_rev04c_nsanku_eval --device cuda --allow-blocked-diagnostic
```

## Share aggregate evidence only initially
Share the audit summary, status and the metadata-only Nsanku discovery files for verification, not external corpus text. Evaluation aggregates: `macro_metrics.csv`, `task_metrics.csv`, `coverage.csv`, `operator_diagnostics.csv`, `paired_contrasts.csv`, `generalisation_gaps.csv`, `embedding_geometry.csv`, `STATUS.json`. Retain query metrics and score matrices locally. `STATUS.json` fingerprints all files including those not transferred. If no cohort can be evaluated, only coverage and status may exist. If required for independent query-level verification later, establish applicable permissions before sharing even pseudonymous record-level metrics. No raw source text/weights are required for initial review.

## Tests and limitations
SELF_TEST.txt and INTEGRATION_TEST.txt record actual tests performed in a Linux CPU environment. Unit test covers FLORES joining by ID, graph equivalence, overlap screening and all-method evaluation. Integration test executes audit and retrieval on synthetic Ewe/Twi records using mocked upstream access and encoder vectors; it covers an empty conservative cohort and output integrity. Actual upstream remote file acquisition, full-corpus CPU operations, and CUDA inference have not been exercised for this package. No new external data or results have been acquired here. Do not interpret synthetic tests as validation of external results. Runtime and full memory needs depend on actual retained counts and hardware.
