# Attention-head interventions

See [the paper](../../paper/manuscript.pdf), Tables 7 and 8. Run `python scripts/check_steering.py` with NumPy from the repository root. The script checks the printed rows against the cell records and regenerates [paired.csv](paired.csv). It does not run model inference.

Table 8 reports MBPP only. The archive retains the five-checkpoint HumanEval subset for reproducibility. It lacks matched controls for the other four checkpoints.

## Interpreting the files

- `by_cell.csv` contains eight-draw MBPP outcomes for four checkpoints. A cell is one checkpoint, problem and language. The first two ordinary draws are shared. The random control averages six fixed pair choices, so it can be fractional. The joint rule retrieves donors using attribution without testing target answers. `contrasts.csv` contains pointwise problem bootstrap intervals.
- `summary.csv` contains seed replay contrasts. For example, `new_draws_fixed_choice_frozen23` keeps the old head choices on new draws. The legacy name `matched_44_random_to_oracle` means equal pool size only. It uses repeated seeds for steering and is excluded from the matched analysis.
- `full_cells.csv` covers the first four checkpoints and `cells.csv` covers the five additional checkpoints. Each contains both benchmarks. Only compare `plain` with `matched` for the seed-matched 44-candidate analysis. Both include the same eight ordinary draws. The 36 additional distinct seeds are paired across policies. Steering rotates through six pairs. The legacy `steer` column reuses the same six seeds across pairs. Blank matched controls for the first four HumanEval models are excluded. Gains and losses count changes in cell coverage. The extra fix and harm fields in cells.csv count candidate-level changes.
- `late.csv` contains the separate late-success diagnostic. Of 394 late successes, 375 had enough distinct failures for calibration. The 322 unflagged cases are not evidence of identical circuits.

## Inference

We resample 32 problem IDs with replacement 10,000 times (seed 257), retaining languages and checkpoints within each draw. The two-sided sign-flip test sums signed problem totals over the exact null distribution. The intervals are descriptive across many explored methods. Identical candidate budgets need not imply identical compute costs. No per-model gains are claimed as confirmed. The two benchmark pools differ in checkpoint composition.

