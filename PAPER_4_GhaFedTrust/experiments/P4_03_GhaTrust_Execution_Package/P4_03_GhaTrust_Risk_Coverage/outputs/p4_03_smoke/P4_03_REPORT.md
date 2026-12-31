# P4_03 development results

Status: COMPLETED_EXPLORATORY_P4_03; 1,800 queries; 1,256 groups.
## Macro task-weighted results

| method              |   accuracy |    risk |   aurc_margin |   aurc_crossfit_probability |   random_order_aurc_reference |   brier_crossfit |   ece10_crossfit |
|:--------------------|-----------:|--------:|--------------:|----------------------------:|------------------------------:|-----------------:|-----------------:|
| aligned_direct      |    0.575   | 0.425   |       0.2231  |                     0.23286 |                       0.425   |          0.11745 |          0.08354 |
| aligned_direct_char |    0.59611 | 0.40389 |       0.19465 |                     0.20211 |                       0.40389 |          0.11771 |          0.08938 |
| graph               |    0.51111 | 0.48889 |       0.28159 |                     0.28537 |                       0.48889 |          0.10444 |          0.08435 |
| graph_lexical       |    0.52611 | 0.47389 |       0.25291 |                     0.25774 |                       0.47389 |          0.10581 |          0.08414 |
| lexical             |    0.52056 | 0.47944 |       0.26024 |                     0.2661  |                       0.47944 |          0.10808 |          0.08582 |
| permuted            |    0.50167 | 0.49833 |       0.28665 |                     0.28962 |                       0.49833 |          0.09729 |          0.07389 |
| rewired_mean        |    0.50333 | 0.49667 |       0.28629 |                     0.28911 |                       0.49667 |          0.099   |          0.0719  |
| text                |    0.50389 | 0.49611 |       0.28683 |                     0.28914 |                       0.49611 |          0.10004 |          0.07433 |

## Scientific limitations

- Query-level correctness is retrieval Success@1, not externally annotated confidence.
- Development-only: models and methods were refined using earlier exploration.
- Crossfold calibration is descriptive; folds already inform the development study.
- Candidate pools vary by fold/task; raw margins are ranked only within fold/task.
- Bootstrap respects group clustering within task but does not constitute an independent test.
- Fixed crossfold margin threshold targets acceptance only; no risk guarantee.
- Isotonic model can produce ties; threshold ties are rejected.
