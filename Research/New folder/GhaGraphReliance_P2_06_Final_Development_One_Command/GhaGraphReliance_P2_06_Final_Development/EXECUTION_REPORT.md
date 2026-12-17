# P2_06 implementation and execution report

**Completed in assistant computational environment:**

1. Implemented unified P2_06 code with training-fitted inductive lexical control, separate degree-preserving rewiring replicates, original graph/score-permuted/E5-only controls, and graph + lexical joint fusion.
2. Verified Python source compilation.
3. Executed Ewe-only 2-outer/2-inner-fold **hash-vector smoke test**: 72 queries, success.
4. Executed Ewe + Ga 3-outer/2-inner-fold **hash-vector smoke test**: 180 queries, success; selected coefficients recorded; 3 independent rewiring replicas; all declared degree-preservation checks passed.
5. Independently reread the uploaded P2_05 query records (37,080, 10 tasks, no duplicate task/query keys), reproducing P2_05 macro E5 0.4927402604, original-graph fusion 0.4984727125, transductive lexical fusion 0.5070443853.

**Not executed here:** The full frozen multilingual E5 P2_06 five-language run. E5 pretrained weights are not locally available here, and no E5 result is invented. The user can run it with the one-command Windows entry point in README.md.

**Interpretation:** P2_06 is the last planned consolidated *development* stage. Independent held-out testing and linguistic validation are separate outstanding requirements before confirmatory statements.
