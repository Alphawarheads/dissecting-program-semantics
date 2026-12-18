# Nine-checkpoint replay

Run `python scripts/report9.py` at repository root to regenerate the figures from aggregate CSVs. Run `python scripts/check_nine.py` to verify task and transfer corrections.

GPU replay sources require the private run tree, original token IDs, model manifests, prediction scores, calibration files, original units5_v1 and hidden5_v1 outputs. Place these subdirectories one level below a run folder under the archive root. Preserve the archived model order and links to the original five directories. The extension reads extension_350_v1 and trio17.

Unit stages are prep, extract, stats and compare. Hidden stages are h5_prep, h5_run, h5_stats, h5_merge, dense, hidden_stats and combine. Language indices run from 0 through 6. These scripts target the archived Slurm layout. Only aggregate measurements are distributed.
