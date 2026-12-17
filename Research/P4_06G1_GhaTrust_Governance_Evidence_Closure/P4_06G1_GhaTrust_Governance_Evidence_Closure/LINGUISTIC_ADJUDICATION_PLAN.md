# Linguistic relevance review protocol — draft, not executed

**Status: PLANNED; no judgments collected.**

1. Obtain written permission for qualified bilingual reviewers to access the sampled data. Identify language qualifications and conflicts of interest.
2. Define graded relevance for translation retrieval: 2 = meaning-preserving translation, 1 = partially relevant/paraphrastic, 0 = not translation, U = cannot judge. Publisher links alone are observed positives, not proof all other candidates are irrelevant.
3. Before sampling or inspecting candidate-test labels, fix the stratification by language, retrieval direction, source, and predicted confidence/error strata **using development data only**; freeze the sampling rule.
4. Have at least two qualified reviewers assess each sampled item independently and blind to model/method identity; record item ID, language, relevance judgments, disagreements and confidence.
5. Adjudicate disagreements with a third reviewer where feasible; report agreement with uncertainty and per-language counts.
6. Exclude test-candidate records from this preparatory review unless a formally approved holdout-adjudication protocol explicitly allows it without contaminating a later confirmatory analysis.
7. Do not treat review completion as a statistical risk guarantee or proof of semantic non-overlap.

Suggested recording header: item_id,language,direction,reviewer_id,judgment,confidence,adjudication_status,notes
