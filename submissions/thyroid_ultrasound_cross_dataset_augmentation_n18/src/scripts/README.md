# Scripts

Run commands from the repository root with `python -m`:

```powershell
python -m scripts.data_loading.build_canonical_manifests
python -m scripts.training.train --help
python -m scripts.training.sanity_check_pipeline
python -m scripts.training.run_factorial_study
python -m scripts.preprocessing.verify_cross_dataset_preprocess
```

Generated canonical manifests remain in `outputs/extracted/`; they are data
artifacts, not source files. The manifest builder expects the ThyroidXL source
files under `data/raw/ThyroidXL/`, the upstream
`outputs/extracted/thyroidxl_manifest_split.csv`, and
`data/TN5000_forReview.zip`.

The preprocessing verifier prints per-sample results and saves visual QC
galleries for `p_base`, `p_percentile`, and `p_nyul`. The baseline
gallery remains `outputs/cross_dataset_preprocess_qc.png`; candidate galleries
are saved with the profile name in the filename. Each gallery labels the sample
row and the three panels: original image with ROI box, ROI crop with 15% context,
and processed model input. Fit the Nyul landmarks first:

```powershell
python -m scripts.preprocessing.fit_nyul_landmarks
python -m scripts.preprocessing.verify_cross_dataset_preprocess
```

Pass `--nyul-landmarks <path>` to use a different frozen ThyroidXL-train
landmark file.

## v2.0 preprocessing screening

After approving the canonical ThyroidXL manifest, fit and freeze Nyul landmarks
from the training partition, then run all three profiles with one pre-registered
shared seed:

```powershell
python -m scripts.preprocessing.fit_nyul_landmarks
python -m scripts.training.run_preprocessing_screening --seed 42 --dry-run
python -m scripts.training.run_preprocessing_screening --seed 42
```

The runner executes `p_base`, `p_percentile`, and `p_nyul` in that
order, each in a fresh process with `C0_none` augmentation. It uses validation
metrics for comparison and does not load or evaluate the internal test or
TN5000 sets. Results, validation predictions, checkpoints, and a run registry
are saved under `outputs/models/preprocessing_screening/`. The comparison CSV
reports each profile's validation ROC-AUC and delta versus `p_base`; a second
CSV reports the preregistered pairwise candidate differences. The JSON summary
identifies the screening leader using the protocol's tie order. This one-seed
screening result is not evidence of seed-robust improvement.

The selected seed and training recipe must be fixed before reviewing results.
Existing run registries are not overwritten. Use `--resume` to continue a
matching registry and `--retry-failed` with `--resume` to retry failed runs.

## Gaussian high-pass sigma screening

The HP-1/HP-2/HP-3 screening uses the same ResNet-18 training recipe, seed,
50-epoch maximum, and `C0_none` (no augmentation) for Gaussian high-pass
sigmas 3, 5, and 7. Only the derived ThyroidXL validation partition is used
for screening; do not use held-out test predictions to choose a sigma.

First generate the visual gallery and diagnostics (validation samples only):

```powershell
python -m scripts.preprocessing.visualize_highpass_screening
```

Each ROI is high-pass filtered as `residual = I - GaussianBlur(I, sigma)`.
The signed residual is encoded symmetrically around gray 127.5: its 99th
percentile absolute magnitude maps to 0/255, with values clipped to that
range. This keeps positive and negative edges distinguishable and limits
outlier-driven scaling. The diagnostics CSV reports this per-ROI scale,
residual standard deviation, saturation fraction, encoded contrast, and
Laplacian variance alongside sample ID and sigma. Inspect the gallery for
nodule boundaries, internal texture, and speckle amplification before
training.

Run all three validation-only experiments with shared seed 42 and the common
v1.6 recipe:

```powershell
python -m scripts.training.run_highpass_screening --dry-run
python -m scripts.training.run_highpass_screening --seed 42
```

The output contains separate checkpoints, validation predictions, summaries,
and a CSV comparing validation ROC-AUC and locked-threshold metrics. The
runner refuses to overwrite an existing run. This one-seed screen is
exploratory; no internal test or TN5000 result is used to select sigma.

After all three training runs complete, the TN5000 primary and full sets can be
evaluated using their locked checkpoints and validation-derived thresholds:

```powershell
python -m scripts.training.run_preprocessing_screening --seed 42 --evaluate-tn5000
```

This creates a TN5000 lock record first, then runs evaluate-only commands for
all three profiles. It also evaluates the locked checkpoint on the ThyroidXL
held-out test split before TN5000. Neither held-out evaluation retrains or
changes a checkpoint/threshold and neither is used to determine the screening
leader. The final comparison CSV contains ThyroidXL validation, ThyroidXL test,
and TN5000 primary/full ROC-AUC values side by side.

## What the screening compares

`p_base` is the baseline. Each of the other two profiles adds one single
processing method on top of it: `p_percentile` (percentile clip) or `p_nyul`
(Nyul histogram standardization). The runner trains the
baseline plus these two variants with the same seed, recipe, and `C0_none`
(no augmentation), so the only difference between runs is the preprocessing
method. Compare validation ROC-AUC to see which method works best.

Other preprocessing profiles available to individual training runs are
`p_base`, `p_square`, `p_percentile`, `p_robust_z`, `p_nyul`, and the
Gaussian high-pass profiles `p_hp_sigma3`, `p_hp_sigma5`, and `p_hp_sigma7`.
Fit Nyul landmarks from the canonical ThyroidXL training partition only; the
screening runner reads them from the default landmarks path.
High-pass profiles `p_hp_sigma15` and `p_hp_sigma20` are also available for
QC and individual training runs.

To run model-free QC for a different ThyroidXL partition/sigma set, specify
`--partition` and `--sigmas`. For example, analyze every train ROI with sigma
15 and 20 (plus the raw baseline):

```powershell
python -m scripts.preprocessing.visualize_highpass_screening --partition train --sigmas 15 20 --output-dir outputs/preprocessing/highpass_train_sigma15_20
```

## Layout

- `data_loading/`: canonical-manifest generation and dataset classes
- `data_preparation/`: upstream ThyroidXL preparation / notebook export
- `preprocessing/`: preprocessing profiles, Nyul fitting, and verification
- `modeling/`: model and metrics
- `training/`: training, experiment orchestration, and sanity check
- `audits/`: dataset and augmentation audits

The `data_preparation/thyroidxl_data_preparation.py` file is a Colab notebook
export and retains its Colab-specific paths; it is separate from the training
entry points.
