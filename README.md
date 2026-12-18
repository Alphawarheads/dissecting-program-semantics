# Dissecting Program Semantics in Small Code Language Models
## A Neuron-Level Study Across Programming Languages and Tasks

## December 18 update · Nine checkpoints

[Full results and scope](tables/nine/README.md) · [Checkpoint summary](tables/nine/summary.csv) · [MLP and head results](tables/units5/comparison.csv) · [Verification script](scripts/check_nine.py)

Across **957,600** T1/P1 attempts, all **38 of 38** eligible model–language groups showed stronger module overlap for the same problem. Only **16 of 38** showed significantly higher overlap for two passes than for two failures. Twenty-five groups had insufficient matched problems. The original five checkpoints have complete coverage across all experiment families.

| Comparison | Supported / eligible |
|---|---|
| Pass advantage across different IDs in one language | 4/38 |
| Same ID across languages, two passes or two failures | 31/64 and 16/64 |
| Related problems, two passes or two failures | 3/35 and 2/35 |
| Cross-task, strict or normalized scoring | 0/1,412 and 5/1,436 |
| Same ID across wording changes on the common cohort | 342/342 |

![Unit locations for the original five checkpoints](figures/unit_locations.png)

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
