# Square/Gaussian Early-Stopping Results (2026-12-08)

This directory contains results for four experiment runs across seeds 3, 4, 5,
42, and 123 (20 run/seed combinations total).

## Included

- `experiment_plan.json`: training configuration, run definitions, and seed list.
- `results.csv`: validation-selected training summary for all 20 combinations.
- `evaluation_thyroidxl_results.csv`: internal ThyroidXL held-out test metrics.
- `evaluation_tn5000_results.csv`: TN5000 primary-test metrics; the approved
  lock record defines the full-test sensitivity policy.
- Per-run `summary_metrics.json`, `training_history.json`, validation
  predictions, and internal/external test predictions.
- `terminal.log` and per-run terminal logs.
- `tn5000_lock_record.json`: approved checkpoint hashes, validation thresholds,
  manifest hash, and test policy used for the TN5000 evaluation.

The per-run prediction files include all three test views where applicable:
ThyroidXL test, TN5000 primary test, and TN5000 full-test sensitivity.

## Model checkpoints

Checkpoint weights are not included. The `last_checkpoint.pt` files exceed
GitHub's 100 MB per-file limit, and uploading the checkpoint set would require
Git LFS storage. The checkpoint SHA-256 values are retained in the run summaries
and TN5000 lock record for provenance.
