# P4_03 development results

Status: COMPLETED_EXPLORATORY_P4_03; 37,080 queries; 9,893 groups.
## Macro task-weighted results

| method              |   accuracy |    risk |   aurc_margin |   aurc_crossfit_probability |   random_order_aurc_reference |   brier_crossfit |   ece10_crossfit |
|:--------------------|-----------:|--------:|--------------:|----------------------------:|------------------------------:|-----------------:|-----------------:|
| aligned_direct      |    0.58271 | 0.41729 |       0.21343 |                     0.21434 |                       0.41729 |          0.10952 |          0.02792 |
| aligned_direct_char |    0.60096 | 0.39904 |       0.1906  |                     0.19154 |                       0.39904 |          0.10613 |          0.02723 |
| graph               |    0.49847 | 0.50153 |       0.29499 |                     0.29565 |                       0.50153 |          0.0935  |          0.02416 |
| graph_lexical       |    0.51685 | 0.48315 |       0.26064 |                     0.26141 |                       0.48315 |          0.09464 |          0.02613 |
| lexical             |    0.51132 | 0.48868 |       0.26479 |                     0.26557 |                       0.48868 |          0.09468 |          0.02686 |
| permuted            |    0.4928  | 0.5072  |       0.30042 |                     0.30088 |                       0.5072  |          0.09397 |          0.02356 |
| rewired_mean        |    0.49319 | 0.50681 |       0.29953 |                     0.29991 |                       0.50681 |          0.09353 |          0.02461 |
| text                |    0.49274 | 0.50726 |       0.3003  |                     0.30072 |                       0.50726 |          0.09366 |          0.02296 |

## Scientific limitations

- Query-level correctness is retrieval Success@1, not externally annotated confidence.
- Development-only: models and methods were refined using earlier exploration.
- Crossfold calibration is descriptive; folds already inform the development study.
- Candidate pools vary by fold/task; raw margins are ranked only within fold/task.
- Bootstrap respects group clustering within task but does not constitute an independent test.
- Fixed crossfold margin threshold targets acceptance only; no risk guarantee.
- Isotonic model can produce ties; threshold ties are rejected.
