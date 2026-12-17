# Consolidated Paper 2 execution report

**Scope:** Training-derived nested grouped TF-IDF / original graph-path pilot; not frozen E5, not a protected test.

## Execution verification
- Input records: 18,561
- Global groups: 9,893
- Input SHA-256: `e66315039fe1ff897b4d0869aeb689fd649198cbbe8f69f6081eb5f3b84723e5`
- Outer evaluation queries: 5,602
- Shared outer groups: 0
- Languages: Ewe

## Macro Success@1 (equal task weighting)
- text_success: 5.6775%
- graph_success: 0.8745%
- fusion_success: 5.8025%
- text_only_success: 5.8025%
- graph_aware_success: 5.7668%

## Interpretation
These results are a computational methodology pilot. Alpha was informed by previously inspected validation data; therefore the results are exploratory. Candidate pools are fold-specific and differ from Paper 1; independent linguistic validation and a new protected test are pending. No E5-based nested experiment is claimed.
