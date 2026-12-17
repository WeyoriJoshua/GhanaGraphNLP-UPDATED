# Computational resource protocol — P1_03 v1.2

Record resource use alongside retrieval quality. Validation-only inference remains the workload; no encoder training or candidate-test evaluation is added.

## Measurements
resource_environment.json: CPU descriptor when available, logical cores, total RAM, OS, Python and package versions, CUDA device/VRAM/runtime/cuDNN, NVIDIA driver summary when nvidia-smi is available, thread settings, RAM measurement method and sampling interval.
resource_phases.csv: synchronized wall time, process CPU seconds, CPU utilization on a one-core=100% basis, item counts/throughput, current-process RSS before/after and sampled peak/increase, sample count, and PyTorch GPU allocated/reserved peaks for marked inference phases. Missing measurements are blank in CSV and null or explicitly unavailable in JSON. The run never substitutes estimated or zero energy/FLOPs for missing measurements.
resource_benchmarks.json: raw repeated timings are retained in the phase CSV; grouped summaries include median, p95 by linear interpolation, minimum, maximum, sample standard deviation and aggregate throughput. Default 2 warm-up calls followed by 5 measured repeats. Five repeats supply a preliminary p95, not a well-estimated service-tail distribution; increase repeats for publication-quality efficiency analysis.
resolved_encoder_identities.json and baseline_report.json: immutable model revision/local checkpoint hashes, parameter count, trainable count (zero), parameter tensor bytes and logical bytes of available cached snapshot files. Parameter bytes exclude buffers; snapshot bytes may include multiple weight formats. These are distinct from RAM/VRAM.

## Phase boundaries
- checkpoint_download_or_cache_access: repository access/download before loading. Cache state is NOT assumed cold. First measured run may already have cached files; identify cold-start studies separately rather than deleting caches automatically.
- cached_checkpoint_cpu_load: loading the prepared local snapshot into CPU memory, separate from download/cache access. Local checkpoints use local_checkpoint_load.
- model_transfer_to_device / model_transfer_to_cpu: timed separately from encoding.
- validation_encode_inclusive_tokenization_transfer: actual inference used to produce predictions; includes SentenceTransformer tokenization and transfer to/from GPU. Within-run cached embeddings are not re-encoded or counted as fresh work.
- warm_encode_workload: first up to 128 deterministic text-sorted validation strings per language. Same workload per encoder, recorded hash, batch size and max sequence length. Warm encoder call includes tokenization and transfers; it does not subtract separately timed tokenization.
- warm_tokenizer_only: independent diagnostic; not added to inclusive encode cost.
- similarity_matrix_cpu: actual sparse/dense CPU query-by-candidate multiplication in blocks. Frozen embeddings are returned to CPU; do not label this GPU search.
- warm_similarity_cpu_workload: repeated first up to 32 queries against the complete task candidate pool.
- warm_query_text_to_top10_cached_candidates: first up to 16 validation query strings, encode plus CPU similarity plus stable sorting/top-10, with candidate embeddings already prepared. Measured latency is the whole selected query workload, NOT individual-query latency or complete database indexing cost. Device transfer of the model is outside this warm workload and separately recorded.
- training_graph_statistics_not_construction: reading/analyzing an existing graph. It cannot recover historical graph-build costs.
- optional profile_graph_construction.run: newly constructs and exports the training graph, with input verification included; counts time and process RAM and output disk size. One fresh run is performed, so no construction latency percentile is claimed.

## Interpretation limits
Process RAM includes the Python/kernel baseline, both resident CPU models, observer overhead, embeddings and other active data; it is not isolated per-model memory. RSS sampling at 100 ms can miss brief spikes. CUDA memory values are PyTorch allocator peaks, not total GPU-board consumption. All CUDA phases synchronize before/after; nested or overlapping measured phases must not be summed. Warm-up/repeated profiling adds runtime and is included in end-to-end run time. Legacy task_metrics.scoring_seconds includes metrics and I/O: use dedicated resource phases for computational comparisons.

Same hardware, batch size, text workload, candidate pool, sequence limit, precision, power settings and warm-up policy are needed for a fair comparison. Other workloads, thermal throttling and laptop power mode are not controlled by this software. Driver/runtime information is recorded, not assumed from previous conversations. Resource outputs on failure preserve completed phases and do not imply a successful baseline run.

Energy, FLOPs, GPU utilization and power are unavailable in this implementation. Dedicated instruments/profilers would be required to claim these. No backfilled hardware measurements or unsupported estimates are reported.

Official API documentation consulted: https://huggingface.co/docs/huggingface_hub/guides/download and https://psutil.io/. PyTorch allocator/synchronization APIs used are checked through CPU tests with mocks here; real Windows CUDA execution remains required. No GPU measurements are fabricated.
