# Result files (src/03_Code/)

| File | Source |
|---|---|
| e1–e4_results.json | Saved by notebooks E1–E4 |
| e5_threshold_results.json | E5a test-set τ sweep (**illustrative only**; τ is chosen on validation, see e5a_tau037_val_selected.json) |
| e5a_tau037_val_selected.json | E5a with τ = 0.37 chosen on validation (main result) |
| e5_improved_results.json | E5b focal-loss run |
| e6_summary.csv, e6_paired_bootstrap.csv | Outputs of cells 12 and 12b of the executed E6 notebook in this folder |
| e6_vs_R0_bootstrap.csv | Output of `E6_cell12c_vs_R0.py` (run as an extra cell after 12b). CI brackets use `;` instead of `,` |
| e7_summary.csv, e7_paired_bootstrap.csv, e7_lr_coefficients.csv, e7_coefficients.png | Outputs of cells 9–10 of the executed E7 notebook in this folder |

`*` = 95 % paired-bootstrap CI excludes 0. Negative counts = fewer errors than the reference.
