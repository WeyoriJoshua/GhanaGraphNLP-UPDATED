# Consolidated Paper 2 execution report

**Scope:** Training-derived nested grouped TF-IDF / original graph-path pilot; not frozen E5, not a protected test.

## Execution verification
- Input records: 18,561
- Global groups: 9,893
- Input SHA-256: `e66315039fe1ff897b4d0869aeb689fd649198cbbe8f69f6081eb5f3b84723e5`
- Outer evaluation queries: 37,080
- Shared outer groups: 0
- Languages: Ewe, Fante, Ga, Kusaal, Twi

## Macro Success@1 (equal task weighting)
- text_success: 5.8554%
- graph_success: 0.6920%
- fusion_success: 5.9476%
- text_only_success: 5.9460%
- graph_aware_success: 5.9460%

## Interpretation
These results are a computational methodology pilot. Alpha was informed by previously inspected validation data; therefore the results are exploratory. Candidate pools are fold-specific and differ from Paper 1; independent linguistic validation and a new protected test are pending. No E5-based nested experiment is claimed.
