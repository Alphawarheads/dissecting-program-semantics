# December 18 results

Each checkpoint contributes 106,400 fresh T1/P1 attempts across 152 HumanEval IDs and seven languages. All nine contribute to the module analysis. The nine-model dataset includes 124,021 passes. A pass means the supplied tests succeeded. One additional pilot checkpoint was excluded after evaluation because it produced no passing answers. Model selection therefore depends on observed outcomes.

Run `python scripts/check_nine.py` at repository root to validate the problem counts, reproduce summary.csv and check the pooled Benjamini–Hochberg adjustments from the released p-values. This check uses only the standard library. The release contains aggregate results, not raw model outputs or weights.

| File | Unit and scope |
|---|---|
| summary.csv | One row per checkpoint. Gains and pass gaps in percentage points are separate medians across eligible languages. |
| E1_problem.csv | 9,576 model, language and problem combinations. Raw counts and within-problem overlap. |
| E1_language.csv | 63 groups. Raw overlaps, coverage, matched estimates, uncertainty and per-checkpoint tests. |
| E21.csv | 63 same-language comparisons across different IDs. |
| E22.csv | 189 language pairs within models. |
| E23.csv | 63 semantic category comparisons. |
| E24_outcomes.csv and E24_contrasts.csv | Eight checkpoints with complete task results. Granite was pending. Strict and normalized scoring are separate. |
| E25.csv | Six checkpoints with complete instruction contrasts. The original five plus LFM2-350M. |

**Full experiment coverage.** Qwen2.5-Coder-0.5B, Qwen2.5-0.5B, Qwen3-0.6B, LFM2-700M and Gemma 3-270M have all experiment families, including the [unit tables](../units5/) and the H5 geometry tables one directory up. Eligibility still applies to each test. Gemma has no eligible matched language. The original five-model estimates remain in the parent directory for direct comparisons with the main figures.

**Reading the tables.** CC denotes two passes, EE two failures and CE a mixed pair. W and B are within-ID and between-ID Jaccard overlaps. Match distinct answers by length and truncation, require five pairs per problem and 20 problems per group. Missing estimates remain blank. E1 uses the original 21 tests per model. For E21–E23 we recompute BH across the included checkpoints, separately for each gap family and jointly for CC, EE and CE within an experiment. E22 also groups the two length checks. E24 uses one family per scoring policy. Missing p-values count as one. E25 retains within-checkpoint corrections. Count common4 rows with at least 20 shared IDs. These contrasts reuse problems and are not independent replications.
