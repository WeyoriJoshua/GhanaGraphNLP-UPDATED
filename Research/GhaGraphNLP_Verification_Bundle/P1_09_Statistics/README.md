# GhaGraphNLP P1_09 — paired validation statistics

This package analyzes the completed P1_08 run; it does not train a model, rerun encoders, or evaluate the candidate-test partition.

## Run on Windows

1. Extract this package and open P1_09_Run.ipynb from the extracted folder.
2. Use your existing research environment, or install requirements.txt.
3. Set SOURCE to the full path of P1_08_20261102T183513_3804e046.zip (the completed results ZIP, not the P1_08 software package).
4. Run the cell. Outputs, checksums, runtime, CPU time and process memory measurements are saved in artifacts/p1_09. The input ZIP is unchanged.

Command-line alternative:

    python analyze.py "C:\path\to\P1_08_20261102T183513_3804e046.zip" --output artifacts/p1_09

## Protocol

There are 4,155 paired validation queries, ten language–direction tasks, and 1,133 global English-pivot groups. Effects are equal-weight averages of task means. A minus B is always the effect direction. Success@1 effects multiplied by 100 are percentage-point differences; MRR effects are reported on the original 0–1 scale.

The same global groups are resampled across tasks in 5,000 bootstrap replicates. Task denominators are recomputed. The percentile intervals are marginal 95% intervals, not simultaneous confidence intervals. Two-sided paired randomization uses one sign per group across all its observations, 9,999 randomizations and plus-one Monte Carlo p-values. Holm correction covers one family of 22 tests: E5 against three baselines and two perturbations against original for each of four methods, for Success@1 and MRR. Seed: 20261102. These are exploratory comparisons chosen after inspecting validation results.

## Results

- E5 minus character_tfidf (success@1): 0.178405, 95% CI [0.155497, 0.201532], Holm p=0.0022.
- E5 minus character_tfidf (mrr): 0.213071, 95% CI [0.191303, 0.235419], Holm p=0.0022.
- E5 minus sentence-transformers/LaBSE (success@1): 0.077954, 95% CI [0.056351, 0.100333], Holm p=0.0022.
- E5 minus sentence-transformers/LaBSE (mrr): 0.076482, 95% CI [0.057275, 0.096207], Holm p=0.0022.
- E5 minus sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (success@1): 0.323832, 95% CI [0.305871, 0.342178], Holm p=0.0022.
- E5 minus sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (mrr): 0.354430, 95% CI [0.338323, 0.371080], Holm p=0.0022.

Numeral removal reduces both metrics significantly for all four methods after correction. Capitalization-proxy removal reduces both metrics significantly for LaBSE, TF-IDF and MiniLM. For E5, the Success@1 change is not significant (Holm p=0.1974); MRR decreases significantly (Holm p=0.0048). A nonsignificant result does not establish equivalence or immunity to the perturbation.

Capitalization deletion is an unvalidated orthographic proxy, not NER or validated name masking. Deletion can remove translation meaning and collapse texts while the original relevance labels remain fixed. These diagnostics cannot establish what linguistic information a model understands.

## Verification and resources

The source run's 115 artifact hashes were checked. All 22 observed effects were independently recomputed from pandas task means and matched within 1e-12. Output hashes passed. The final host run uses CPU only; resource_environment.json records its actual runtime and memory method. The Unix host uses the OS process-lifetime RSS high-water mark to avoid container PID-namespace ambiguity. Windows normally uses sampled psutil process RSS. Energy and FLOPs were not measured.

The results are conditional on fixed checkpoints, corpus, candidate pools and training run. They do not measure training-seed uncertainty. Final-test evaluation, human linguistic assessment, release permissions, public reproducibility and manuscript integration remain pending.

## Files

- analyze.py: portable analysis and resource observer.
- P1_09_Run.ipynb: Windows notebook entry point.
- requirements.txt: Python dependencies.
- verified_host_results/: actual analysis outputs from the uploaded P1_08 run, including full comparisons, per-task sample sizes, provenance, resources and checksums.
