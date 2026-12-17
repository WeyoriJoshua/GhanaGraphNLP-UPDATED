# Leakage review — pending evidence

Use provenance metadata to identify document IDs, source domains, authors, parallel source pages, and translation families across partitions. Report collisions separately from exact and punctuation-normalized text overlap.

For semantic similarity, pre-register the embedding method and review threshold on development data, then flag—not automatically label—high-similarity records for human review. Never infer no semantic leakage from zero exact collisions.

This package does NOT read `test_candidate.csv`; a future metadata-only audit of the test partition requires separate approval and a recorded protocol.
