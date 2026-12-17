# Frozen encoder execution revision — 2 November 2026

Same validation queries, full candidate pools, observed positives, metrics, TF-IDF parameters and split as v1.0. Changes: neural encoders enabled; model downloads permitted; batch size 8; explicit CUDA-when-available selection; one model on GPU at a time; inference_mode; within-run embedding cache across directions; early resolved identity export. No previous outputs are overwritten. Statistical TF-IDF is refit on training text only; no neural parameter updates occur. Candidate-test text is not encoded or scored by the neural baselines. The input graph remains the training graph.

The earlier CPU TF-IDF result differed slightly from the Windows result. This package does not claim to resolve that numerical/version discrepancy, and does not conflate it with neural quality. Use the newly recorded environment and scores when interpreting local results. Checkpoint identities are resolved to immutable revisions before online loading, but library and hardware differences can still affect numeric results.

Paper baseline scope: these are initial frozen multilingual references, not a complete competitive baseline set or a novelty demonstration. Prior exposure, source licence and linguistic-review limits remain documented. Development runs are allowed; no final test authorization is granted by this package.
