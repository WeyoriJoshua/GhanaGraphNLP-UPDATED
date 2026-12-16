# P2_REV_02B — readiness and historical replay

From your existing revision directory, extract this ZIP beside the unchanged P2_REV_02A_engine directory and New folder.zip. Do not replace prior outputs.

1. `python P2_REV_02B_tools/readiness.py "New folder.zip" --output P2_REV_02B_local_readiness.json`
2. `python P2_REV_02B_tools/replay.py "New folder.zip" outputs/P2_REV_02A_smoke --output outputs/P2_REV_02B_smoke_replay --allow-smoke`
3. Upload readiness JSON and smoke replay REPLAY_STATUS.json. The smoke replay must never be used as performance evidence. Readiness checks local model snapshots, available packages, CUDA visibility, disk and CPU model loading. If multiple snapshots are available, report them first; `--revision` is available for an explicitly selected cached commit. No model download occurs in this readiness script. The archived historical E5 commit is unknown; a currently available snapshot is not proof of identity.

After readiness review only: the full score engine uses `--backend e5 --revision <verified 40-character commit> --device cuda --batch-size 32 --chunk-size 48 --rewires 5` with a NEW output directory. Then use replay.py on that full cache without --allow-smoke. Do not optimize on outer evaluation or use the old candidate-test partition. Replay selects weights from inner data only, compares complete query-level metrics to the archived outputs, and reports differences rather than suppressing them. Historical recall10 names are retained for matching but mean Hit@10. Full E5 and full-cache replay have not been executed here. Full scale RAM, runtime, and numerical equivalence behavior remain unverified. The readiness report contains local paths and hardware info; review before sharing outside this project.

Reference execution: archive inventory checks passed; 90 task inventories reconciled on a freshly generated hash-smoke cache, 692 outer query rows. Reference local model probe was blocked by missing sentence-transformers and unavailable CUDA in the reference environment. These are readiness limitations, not experimental failures.
