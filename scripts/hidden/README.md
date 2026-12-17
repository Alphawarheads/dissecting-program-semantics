# Hidden states on repeated T1 generations

Run python scripts/check_results.py and python scripts/hidden/hidden_plot.py from the repository root using requirements.txt. The figures need only the released CSVs. CC compares passing answers between models and EE compares failures. MC and ME restrict both to the same matched problems. The delta condition uses pass minus fail. Layers are one-based.

## Private input pipeline

For replication place h5_*.py, dense.py and hidden_stats.py in a study directory under the private experiment root. The root contains data/full_repeat/tasks.jsonl, checkpoint manifests, original prediction and score shards, scripts/cross_model_stats/analysis.py (the archived cohorts implementation), and per-language NPZs. The extraction environment used PyTorch 2.7.1 and Transformers 4.57.1. No raw traces, answers or weights are in this repository.

Run scripts with SLURM_ARRAY_TASK_ID set to each index, waiting for each stage. Use 0–4 for h5_prep.py and h5_run.py smoke, 0–159 for h5_run.py full, 0–6 for h5_stats.py followed by h5_merge.py once. Run hidden_stats.py and dense.py over 0–6. Place study17 CSVs under results17 beside combine.py and run python combine.py --merge to regenerate the adjusted tables. Use the same random seeds and NumPy version for exact Monte Carlo replication.

## Estimands

We average each decoder block output over nonempty answer tokens after stripping terminal stop tokens, then equally over matched answers per problem and outcome. We use the existing deduplication, cutoff and within-eight-token matching rules. Each ID needs at least five pairs. Twenty shared IDs are required. Input length is measured in prompt characters and output length in generated tokens. Joint OLS with an intercept removes these terms separately by model, language, block, coordinate and analysis cohort. Identical inputs also cancel in within-ID differences. This adjustment does not remove syntax, content or all nonlinear length effects.

H5_dense reports adjusted U-centered linear CKA, top-five PCA variance fractions and mean squared principal cosines between top-five subspaces in shared problem space at every layer pair. H5_cross tests nearest blocks at ten relative depth midpoints. Within each comparison, ID permutations test positive CKA. A shared pass/fail swap at each ID in both models tests a two-sided gap under joint exchangeability. H5_within measures the mean cosine of distinct problems' unit-normalized pass-minus-fail vectors. Random signs per problem test positive directional consistency. We use 4,999 randomizations, 3,000 problem bootstrap draws weighting distinct-ID pairs by products of counts, and pointwise percentile intervals conditional on the fitted adjustment and centered kernels. BH families are CC, EE and CC minus EE (170 each), plus the 500 within-model contrasts. Support requires q below .05 and an interval excluding zero in the tested direction. Thresholds are exploratory. Overlapping tests are dependent.

A recurring direction in full answers does not identify the token where an error occurred or prove steering efficacy. Select directions on disjoint development families, tune on validation, and compare to zero, sign-reversed and norm-matched random directions under identical decoding budgets on untouched families.
