# December 19 results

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
| E24_outcomes.csv and E24_contrasts.csv | All nine checkpoints, 2,520 tests per policy. Strict and normalized scoring are separate. |
| E25.csv | Nine checkpoints with two cohorts, six opening pairs and three outcomes per language. E25_summary.csv gives common-cohort medians in percentage points. CC_unique excludes identical code. CC_opening holds the opening fixed across different problems. |

## Fine-grained results

- [Unit comparison](units/comparison.csv) has 124 rows. Each group has two unit types except LFM2-350M Java with zero retained problems. Cells and layers give problem and layer estimates. D = CC minus EE. S = (CC + EE)/2 minus CE. C denotes pass and E fail. Each correction uses 126 planned tests, including missing tests at p = 1. The 38 eligible groups contain 29,938 of 32,129 pairs.
- [Figure 1](effects63.csv) uses percentage points. Single-ID estimates for Gemma Java and LFM2-350M Haskell use the archived module figure and the two matched off-diagonal means respectively.
- [Coverage](hidden/coverage.csv) tracks 9,576 cells. PCA and pairs include descriptive cohorts. [Adjusted comparisons](hidden/H9_cross.csv) cover 83 intersections at ten depths. [Directions](hidden/H9_within.csv) include 880 block tests. [Layer grids](hidden/H9_dense.csv) include all block pairs.
- Older five-checkpoint files outside this directory are historical.
