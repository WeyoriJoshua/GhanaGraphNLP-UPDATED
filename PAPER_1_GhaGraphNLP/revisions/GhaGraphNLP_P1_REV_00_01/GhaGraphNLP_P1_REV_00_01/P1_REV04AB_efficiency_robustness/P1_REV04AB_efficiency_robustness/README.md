# GhaGraphNLP — P1_REV_04AB

Validation-only resource, retrieval efficiency and robustness diagnostics. The unresolved human annotation and semantic overlap gate is deliberately preserved. No candidate-test scoring, external generalisation, automatic repartitioning or invented labels.

## Prerequisites and execution (Windows PowerShell)

Extract this directory into the main P1_REV_00_01 project. **Remain in the main project root** (where `.venv`, `inputs`, and `outputs` reside). The package contains byte-identical copies of the previous core, reconstruction and consolidated benchmark helpers, so do not copy individual files into another directory or replace your existing scripts.

```powershell
.\.venv\Scripts\python.exe -m pip install psutil threadpoolctl
$runner = Get-ChildItem .\P1_REV04AB_efficiency_robustness -Recurse -File -Filter p1_rev04ab.py | Select-Object -First 1
if ($null -eq $runner) { throw 'Extract the package first.' }
.\.venv\Scripts\python.exe "$($runner.FullName)" --self-test
if ($LASTEXITCODE -ne 0) { throw 'Self-test failed.' }
.\.venv\Scripts\python.exe "$($runner.FullName)" --cpu-threads 1 --batch-size 8 --output outputs/p1_rev04ab --allow-blocked-diagnostic
```

Defaults: inputs/train.csv, outputs/p1_semantic_audit, outputs/p1_semantic_embeddings/semantic_embeddings.npz and semantic_manifest.json, outputs/p1_rev02c_benchmark. All benchmark score and embedding files must remain in place. Existing manifests and source checksums are checked. Live neural profiling requires CUDA and the exact local cached E5, LaBSE and MiniLM snapshots. No automatic downloads. If a checkpoint is missing, restore the exact pinned snapshot first; if CUDA is unavailable, `--skip-live-neural` permits a **partial** diagnostic in a fresh output directory. Do not confuse it with the full experiment. For CUDA OOM, use `--batch-size 4` and a fresh output directory; record the changed batch size. Keep the laptop plugged in, use the same power mode, close competing jobs and record environmental conditions. Existing outputs are never overwritten. The script writes interim CSVs, but a successful completion requires STATUS.json; no resume support. The 20-iteration EM fits are intentionally repeated to measure construction cost.

## Protocol

- Factorised graph, flattened graph, aggregate table and lexical EM reconstruct the same training-only incidence, IDF and scoring implementations as P1_REV_02A. Character TF-IDF uses P1_REV_02C settings. Cached dense CPU scoring uses the saved float64-converted embeddings. Every primary cached score matrix is checked against the verified previous scores (absolute tolerance 1e-10, except float32 char TF-IDF 1e-6). Top-1 agreement is logged separately. Live GPU query encoding uses the pinned model and recorded prefixes/max lengths; numerical differences against cached results are reported rather than hidden.
- Construction measures specific phases, not total graph ingestion/export. Shared sparse setup includes validation features; do not count the entire setup as unique to every method. Matrix storage is array payload, excluding Python vocabularies/metadata, serialized graph files, compression and allocator overhead. Neural parameter bytes are reported separately; E5 and CSLS share weights/vectors.
- Cached CPU scoring is distinct from raw-query CPU scoring and live CUDA encoding + CPU ranking. Timing includes deterministic stable top-10 sorting and candidate feature slicing. For cached/raw CPU profiles: same deterministic sample of up to 24 queries per task, three repetitions at batch sizes 1 and 8, nested 25%, 50%, 100% candidate subsets. Live CUDA query profile uses up to 16 queries, two repetitions, full candidate pool. CSLS measures the entire validation query batch and recalculates density terms; not online single-query latency. Warmups excluded. Checkpoint load uses local cache, not network time. CPU numerical libraries constrained by threadpoolctl; system threads are not controlled. P95/P99 with few samples are descriptive. Memory uses a separate 10 ms sampled process RSS probe, not an isolated peak. CUDA memory is PyTorch peak allocated bytes, not total VRAM; includes resident weights. Timing profiles are conditional on the device and process; not a definitive hardware-normalized comparison.
- Query stress uses Unicode casefolding, punctuation replaced by spaces, decimal digits masked as 0, deterministic approximately 10% whitespace-token removal (at least one when >=2 tokens). Candidates and publisher relevance unchanged; no meaning-preservation claim. Sparse methods compare reconstructed clean scores; live neural methods compare live clean query encoding against the same cached candidates. All 14 methods undergo shared candidate-pool subsampling (50%,75%, three realisations each). All positive IDs must remain for an eligible query; the full-pool comparator uses the same eligible queries. CSLS density is recalculated using all task queries and the reduced candidate inventory. No generalisation to larger pools or external data. No significance tests are produced by this package.
- Seed 20261208. Equal-direction macro means for stress; raw latency and task-level outputs retained. Timing sample sizes, perturbations and thresholds are new exploratory design choices, not validated optimal settings.

## Output files

- STATUS.json: completed diagnostic status, fingerprints, software/hardware details and output hashes.
- baseline_accuracy.csv: verified P1_REV_02C accuracy for nine primary methods.
- construction.csv, storage.csv, retrieval_memory.csv: resource measurements.
- latency_raw.csv, latency_summary.csv: repeated timings and throughput (batch times, not per-query latency when batch >1).
- neural_profile.csv: CUDA checkpoint load and query/candidate encoding resource use (not in partial CPU run).
- score_checks.csv: matrix comparison and top-1 agreement.
- query_stress.csv, query_stress_task.csv, query_stress_macro.csv: stress outcomes (query IDs only, no sentence text).
- candidate_pool_stress.csv, candidate_pool_macro.csv: matched conditional subset results.

Compress the completed output directory and upload the archive only if authorised. It contains query identifiers and metrics, not text or model weights. Do not upload cached model weights or embeddings.

## Tests and limitations

`--self-test` exercises sparse factorisation, aggregate controls, EM, transformations, candidate subset logic, timing and memory helpers. `test_cpu_integration.py` creates a tiny synthetic fixture with ten tasks and runs the complete CPU path using a temporary copy with adjusted corpus-count checks. No changes to production gates. The fixture is deliberately artificial and cannot establish scientific validity. Both tests passed in the authoring environment; the full real corpus and CUDA path have not been run there. No human judgments have been supplied or fabricated. Final publication readiness remains blocked.
