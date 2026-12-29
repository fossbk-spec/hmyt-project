# Repository Folder Structure

This guide describes the repository as it currently exists and the role of its
main folders. Generated data and local dataset availability can change over
time.

## Top level

```text
Thyroidxl-/
├── .gitignore
├── README.md                           # Project overview and quick start
├── data/
├── deliverables/
├── notebooks/
├── outputs/
├── reports/
├── scripts/
└── FOLDER_STRUCTURE.md                # This guide
```

### `data/`

Local dataset material, metadata, and data-related artifacts:

- `train/` and `test/`: image and label folders; `test/` also contains
  original labels and masks.
- `stats/`: patient metadata, patient split lists, and figures.
- `extracted/`: TN5000 audit CSV/JSON artifacts.
- `.cache/huggingface/`: local cache data.
- Dataset-related notebooks and metadata support data preparation.

The manifest builder expects its ThyroidXL source files under
`data/raw/ThyroidXL/` and the TN5000 archive at `data/TN5000_forReview.zip`.
These source data files are local inputs and are not committed.

### `outputs/`

Generated project artifacts. `outputs/extracted/` currently contains TN5000
audit outputs. The canonical-manifest builder writes
`thyroidxl_canonical_manifest.csv` and `tn5000_canonical_manifest.csv` here
when run with its required inputs. Generated canonical manifests are local
artifacts and may need to be rebuilt after a fresh clone.

### `scripts/`

Python source, grouped by responsibility. See [scripts/README.md](scripts/README.md)
for run commands.

- `data_loading/`
  - `build_canonical_manifests.py`: reads the source datasets and writes the
    canonical CSV manifests to `outputs/extracted/`.
  - `dataset.py`: dataset classes that read samples using those manifests.
- `data_preparation/`
  - `thyroidxl_data_preparation.py`: Colab notebook export for upstream
    ThyroidXL preparation and exploration; retains Colab-specific paths.
- `preprocessing/`
  - `preprocess.py`: image preprocessing implementation.
  - `verify_cross_dataset_preprocess.py`: preprocessing verification utility.
- `modeling/`
  - `model.py`: model definition.
  - `metrics.py`: evaluation metrics.
- `training/`
  - `train.py`: model training and evaluation entry point.
  - `run_factorial_study.py`: runs and aggregates augmentation experiments.
  - `sanity_check_pipeline.py`: checks dataset, model, and loss wiring.
- `audits/`
  - `audit_tn5000_archive.py`: structural and annotation audit for TN5000.
  - `audit_candidate_augmentation*.py`: augmentation candidate audit scripts,
    including versioned v14, v15, and v16 variants.
- `__init__.py` files make the groups importable as Python packages.

### `reports/`

Research protocols, dataset and pipeline audits, review materials, result
reports, and the `evidence/` folder containing supporting audit artifacts.

### `notebooks/`

Jupyter notebooks, including the ThyroidXL preparation/exploration notebook
exported into `scripts/data_preparation/`.

### `deliverables/`

Presentation and other packaged outputs intended for delivery.

## Typical code flow

```text
source data
    └── scripts/data_loading/build_canonical_manifests.py
          └── outputs/extracted/*_canonical_manifest.csv
                └── scripts/data_loading/dataset.py
                      ├── scripts/preprocessing/preprocess.py
                      └── scripts/training/train.py
                            ├── scripts/modeling/model.py
                            └── scripts/modeling/metrics.py
```

Run package entry points from the repository root, for example:

```powershell
python -m scripts.data_loading.build_canonical_manifests
python -m scripts.training.train --help
```
