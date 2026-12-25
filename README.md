# Dissecting Program Semantics in Small Code Language Models
## A Neuron-Level Study Across Programming Languages and Tasks

## Manuscript checks

Run `python scripts/descriptive_checks.py` to reproduce the [MLP matching thresholds](tables/checks/mlp_thresholds.csv), [reserved-set ablation](tables/checks/held_ablation.csv) and [MBPP breakdown](tables/checks/mbpp_languages.csv) from archived summaries. The first keeps the original 38 groups and re-averages over retained cells within each problem, then over IDs. The second compares aggregate counts within each cell, which cannot identify individual edits. The language breakdown is exploratory.

## Does attention-head steering improve solution coverage?

[Compiled paper](paper/manuscript.pdf) | [Main source](paper/neurips_2026.tex) | [Intervention section](paper/steering.tex) | [Paired results and replication](tables/steering/README.md)

Across 32 MBPP problems, six languages and nine checkpoints, coverage at 44 candidates was 51.79% for ordinary sampling and 52.78% for head steering with matched seeds. The unrounded difference was +0.98 percentage points (95% problem bootstrap interval [-0.06, 2.08], two-sided sign-flip p = 0.105). This experiment leaves the average effect uncertain.

The separate eight-draw experiment used donor retrieval on four checkpoints. Granite gained 4.69 points initially and 1.56 points when replaying the same choices with new seeds. These are exploratory estimates. Compile the current source in paper/ with the NeurIPS 2026 style file from the course template. The PDF is the Overleaf build.

## Dynamic exploration across nine checkpoints

[Paired results and bootstrap intervals](tables/exploration/paired_summary.csv) | [Method, data dictionary and replication](scripts/exploration/README.md) | [50 slots](tables/exploration/full114) | [100 slots](tables/exploration/budget100)

In Section 8.3, the development comparison at 50 draws reached 73.21% with either the full rule or the logits-only ablation, versus 66.07% with ordinary sampling. On reserved problems at 100 draws, the two exploration policies covered exactly the same cases (37.75%), versus 38.00% for ordinary sampling. Table 6 uses the actual order of draws. Table 5 estimates coverage over random subsets of the baseline pool.

## December 19 update · Nine checkpoints

[Full results and scope](tables/nine/README.md) · [Checkpoint summary](tables/nine/summary.csv) · [MLP and head results](tables/nine/units/comparison.csv) · [Verification script](scripts/check_nine.py)

Across **957,600** T1/P1 attempts, all **38 of 38** eligible model–language groups showed stronger module overlap for the same problem. Only **16 of 38** showed significantly higher overlap for two passes than for two failures. Twenty-five groups had insufficient matched problems. All nine have unit, hidden-state and task results. All nine have wording controls.

| Comparison | Supported / eligible |
|---|---|
| Pass advantage across different IDs in one language | 4/38 |
| Same ID across languages, two passes or two failures | 31/64 and 16/64 |
| Related problems, two passes or two failures | 3/35 and 2/35 |
| Cross-task, strict or normalized scoring | 0/1,597 and 0/1,621 |
| Same ID across wording changes on the common cohort | 592/594 |

Passing programs shared more top-ranked MLP neurons than failing programs in **38/38** eligible groups (median difference 2.98 percentage points). Heads showed a supported advantage in **28/38** (1.39 points). Gemma has only descriptive estimates. LFM2-350M has no matched Java problem.

![Pass minus fail overlap. Filled circles indicate support, open circles inconclusive estimates, triangles fewer than 20 problems.](figures/effects63.png)

Across 83 eligible model-pair and language combinations, median adjusted CKA at 95% depth was .718 for passes and .726 for failures. None of 830 gaps met the adjusted criterion. The median within-model cosine of pass–fail directions was .060.

![Alignment and pass–fail directions](figures/geometry9.png)

Run `python scripts/report9.py` with NumPy and Matplotlib to verify matched counts and unit corrections and regenerate both figures. See [hidden states](tables/nine/hidden/), [units](tables/nine/units/) and [replay methods](scripts/replay9/README.md).

## Wording controls and the transition to steering

[Checkpoint results](tables/nine/E25_summary.csv) · [All contrasts](tables/nine/E25.csv) · [Paper section](paper/wording9.tex) · [Transition](paper/transition.tex)

Run python scripts/wording9.py to check the 2,268 rows and regenerate the summary. Of 63 groups, 33 had at least 20 matched IDs across all openings. Hunyuan supported 108/108 comparisons and ERNIE 88/90. The two exceptions were ERNIE JavaScript P1/P4 (pass versus fail) and Rust P2/P4 (two failures). Shared specifications remain a possible explanation. These associations motivate paired tests of repairs and regressions.

## Original five-checkpoint study


This repository accompanies the December 17, 2026 paper snapshot. We study recurrence of high-attribution modules in 532,000 T1 generations from five checkpoints, seven programming languages and 152 shared HumanEval problems. Head-level evidence is exploratory. Repeated module selection alone cannot establish a causal circuit.

| Experiment | Measurement | Snapshot |
|---|---|---|
| 1 | Same problem, repeated attempts and outcome separation | 1,076 of 1,202 eligible instances had positive pooled same-ID gains |
| 2.1 | Different problems within one language | 3/21 supported pass vs. fail differences |
| 2.2 | Matched IDs across languages | 25/34 supported passing contrasts, 16/34 failing |
| 2.3 | Related vs. unrelated problems | 3/18 supported passing contrasts, 2/18 failing |
| 2.4 | Five tasks at a common attribution position | 0/897 supported under strict scoring. T2 had severe JSON formatting failures |
| 2.5 | Four versions of the opening instruction | 324/324 supported ID gains across four eligible models. Gemma 3 had too few matched problems |
| 2.6 | Matched hidden states | 170/170 pass and 167/170 fail alignments supported. No supported pass versus fail gap |

![Hidden states by depth](figures/hidden_layers.png)

[Layer grids](figures/hidden_grids.png) · [Methods and replication](scripts/hidden/README.md). Granite T1 is a separate replication. The five-model cohort is unchanged.

## Reproduce the paper summaries and plots

Run these commands from the project root in a clean Python environment. The summary check uses the standard library. Figure generation uses the pinned plotting dependencies.

```sh
python scripts/check_results.py
python -m pip install -r requirements.txt
python scripts/figures.py
```

See the [data dictionary](tables/README.md) for the CSV tables, eligibility rules and scoring policies. The summary script recomputes aggregate counts and medians from the tables and reads their stored statistical support flags. It does not rerun the permutation tests.

![Module recurrence and matched head frequencies](figures/recurrence.png)

Figure 1 uses the 100-row binary selection matrix in [module_selection.tsv](figures/module_selection.tsv). The first column indicates passing. The next 48 alternate attention and MLP inclusion indicators for layers 0 through 23. The lower panels use the matched head counts in [E1_heatmap.csv](tables/E1_heatmap.csv).

![Contrasts across questions, languages and categories](figures/contrasts.png)

Figure 2 shows eligible comparisons in percentage points. Filled dots meet the support criterion. Orange bars mark medians. The horizontal scales differ across panels.

## Statistical analysis with private inputs

The [statistical scripts](scripts/statistics) preserve the analysis routines for researchers with access to the underlying run artifacts. Raw answers, model weights, private traces and cluster launch files are excluded. These scripts require the original intermediate inputs and write derived data outside the frozen tables.

- **Experiment 1** — Set `STATS_DIR` to a directory containing the per-language NPZ records and run `python scripts/statistics/analysis.py --language python`. Use `--smoke` for a reduced test. The records store problem ID, seed, length, outcome, code hash, truncation and top-module membership.
- **2.1 and 2.2** — Run `transfer.py` with the Coder NPZ files under `results/statistical_review_v1` and the other models under `results/cross_model_repeat_v1/<model>/statistics`. The script checks the results against the frozen E1 summary.
- **2.3** — With those same inputs and PyTorch installed, run `categories.py 0 1` and then `aggregate_categories.py`. Category labels are provided in `groups.txt`.
- **2.4** — Run `tasks.py` with `cases.json` and the 20 numbered JSONL attribution shards in `results/xtask24_v1`.
- **2.5** — Set `MODEL_KEY` and run `wording.py` with the P1 statistics under `results/cross_model_repeat_v1/<model>/statistics` and P2 through P4 under `results/multi_prompt_v1/<model>/<opening>/statistics`. This is the multi-model driver.

Keep subsequent analysis snapshots in distinct commits so each version of the paper can reference the exact results it reports.

## Paper tables and language heatmaps

Run `python scripts/paper_tables.py` after installing requirements. The script reconstructs the ten paper summary CSVs and the two-panel figure below from repository inputs. It does not sample models or change upstream estimates. The [table guide](tables/README.md) defines the units and missing values.

![Median same-problem advantage across programming languages](figures/language_pairs.png)

The paired reference audit covers 368 implementations of 23 Exercism tasks. The broader index lists 5,299 candidate families with grading evidence. No model was evaluated on this separate index in this analysis.
