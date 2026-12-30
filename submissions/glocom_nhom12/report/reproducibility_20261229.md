# N12 / ET4248E — Reproducibility response, 29 December 2026

## Version and scope

- Official Final submission: [PR #36](https://github.com/fossbk-spec/hmyt-project/pull/36), branch `submit/glocom-nhom12`, directory `submissions/glocom_nhom12/`.
- SHA reviewed by instructor: [b250e2cfea006f05a7cd326c334e26ab45c93f1d](https://github.com/HanhPh1208/hmyt-project/commit/b250e2cfea006f05a7cd326c334e26ab45c93f1d). This revision is a response to that review, not a claim that a new submission was accepted. The current immutable revision is the PR head SHA (use `git rev-parse HEAD` after checkout; do not substitute the KT3 SHA).
- KT3 exam answers: [087d5a6c6071ece04ecae570297cd7f655624304](https://github.com/HanhPh1208/hmyt-project/commit/087d5a6c6071ece04ecae570297cd7f655624304), branch `gd7-ieee-paper`, `submissions/glocom_nhom12/report/bai_kiem_tra/`. This is not the Final model submission.
- Report version: [ET4248_N12_REFUGE_IEEE_Final.docx](ET4248_N12_REFUGE_IEEE_Final.docx), SHA-256 `71ede4c80fa2c9715e016b772f04b85a44f37822a366d2daf663ab9841d6bf33`; [text summary](bao_cao_final.md), SHA-256 `9a4b8c0c66789995651c38fcebab07a835c43d0915bf1d40ea2199c8bb98fb4c`. Both unchanged.
- `submission.json` records milestone **m4** and original submission date; the PR is the Final project record. Do not invent a different milestone or change submission date. Historical KT3 is separately versioned.

## Quick check from a clean checkout (no medical data, no GPU, no model weights)

From the group folder, use Python **3.13.7** (CPU score replay verified on Windows x64). Create an isolated environment, then run:

```sh
python -m venv .venv
# Activate .venv using the appropriate shell.
python -m pip install -r src/requirements.txt
python src/reproduce_m4.py --smoke
```

Expected: `status: PASS`, n=4, TP=FN=FP=TN=1, ROC-AUC=0.75, AP=0.8333333333333333, sensitivity/specificity/F1/accuracy=0.5. This is an intentionally artificial numerical fixture with known answers. It exercises the evaluation code, not the trained classifier.

## Exact archived prediction replay (authorized access required)

The original backup of 26 November 2026 contains `glaucoma_v2/oof_predictions.csv`. Required SHA-256: `e07512b8cfce8dbe45133cbcc4dbf8ad67e1c7c0ec4e08672245c66292ee3a08`. Required columns `ImgName, split, Label, oof_prob`, original row order. The script checks the frozen hash before loading the CSV; do not replace its checksum with one computed from a different file. Obtain the archive from the group through an authorized private channel only; no patient records, row-level CSV or weights are committed.

```sh
python src/reproduce_m4.py --oof /private/authorized/oof_predictions.csv --out /private/new_m4_replay.json
```

Expected pooled OOF: n=800 (80 positives); AUC 0.94890625, AP 0.8677654832060747; TP/FN/FP/TN 71/9/22/698; sensitivity 88.75%, specificity 96.944444%, precision 76.344086%, F1 82.080925%, accuracy 96.125%; class-prior AUC 0.5. Fold-level counts and metrics must also match the frozen JSON. The original Youden cutoff 0.0427973084151744 was selected on these OOF scores; fixed-score bootstrap estimates are descriptive, not independently validated. See [original score summary](../src/verified_metrics_summary.json) and [aggregate audit](../src/m4_oof_audit_aggregate.json).

The [artifact manifest](../data/m4_artifact_manifest.json) also pins all five retained EMA checkpoint SHA-256 values. They identify existing weights, not a claim that model replay succeeded.

## Original input and historical model environment

- Organizer: [REFUGE 2018](https://refuge.grand-challenge.org/REFUGE2018/), [terms](https://refuge.grand-challenge.org/Rules/). Original prepared source recorded by archived notebook: Kaggle `arnavjain1/glaucoma-datasets`, folder `REFUGE`; version 4 is the version available at the previous source check, **not a proven original archive checksum**. Organizer/host terms and permission apply. No automatic download or redistribution.
- Expected prepared directory: `REFUGE/train/index.json`, `REFUGE/train/Images_Cropped/`, equivalent `val/` paths. Each development partition 400 images (360 negative, 40 positive). Run the existing `src/verify_authorized_data.py --root /private/REFUGE --out /private/data-audit.json` on authorized data only. Its hashes check local integrity and exact encoded duplicates, not equivalence to the missing original crop archive or patient/eye identity. No test access in this replay.
- Notebook metadata and saved output: Python 3.13.16, Linux x86_64, Tesla T4, CUDA, timm 1.0.31, 4 workers. Exact historical PyTorch, torchvision, CUDA toolkit/driver and OpenCV versions and pretrained-weight hashes were not preserved; do not pretend the CPU replay lock reconstructs that environment. The original notebook includes an unpinned timm installation and historically included test inference; it is an historical artifact, not the safe clean-check entry point. No fresh training or challenge-test inference authorized here.
- Hybrid ConvNeXt-Tiny + ResNet-RS50, cropped RGB 384×384, per-image CLAHE, seed 42; 5 folds, batch 16, 30 epochs/fold, EMA and TTA. The 150 archived epoch records are evidence of historical training, not 150 independent reproduction runs.

## Evaluation and leakage limits

The 800 labelled development images are split by image ID, stratified by label and camera (five folds of 640 train/160 validation); zero exact ID overlap, every image held out once. **Patient/eye grouping is unavailable and not verified**. Do not claim patient-independent validation from distinct filenames. Crop generation provenance also remains unresolved. 400 additional challenge test images have no usable labels for this analysis; no independent challenge-test metrics are reported. A separate RIM-ONE DL KT2 segmentation experiment and later PPTK F0 study cannot be used to fill missing REFUGE automatic OD/OC segmentation or vCDR metrics.

## Executed checks

[Machine-readable verification record](reproducibility_checks_20261229.json): clean source snapshot at commit 2b4e4a879e584607a555f12a9ca6520a55ac06df; fresh CPU venv with pinned packages, pip check PASS; synthetic fixture PASS; mismatching CSV SHA rejected; exact original 800-row score replay PASS (all five folds match); course validator PASS. Static reviewer: 25 PASS, 4 WARN, 0 FAIL, 5 MANUAL, 6 N/A. The subsequent evidence-only commit adds this record, with no changes to the tested Python source.

## Status of reproduction levels

| Level | Status |
|---|---|
| Public repository and arithmetic smoke | Synthetic known-output check; see recorded run |
| Exact archived score reproduction | Same 800 archived OOF rows, hash verified; see recorded run |
| Historical model inference | Prior bounded five development cases: two met parity at 1e-4; three did not. Not a complete replay |
| End-to-end training from raw images | NOT RUN: upstream crop and exact historical environment not authenticated; data rights required |
| Independent labelled challenge-test evaluation | NOT RUN |
| Clinical diagnostic deployment | NOT VALIDATED; F0/Grad-CAM locked in research demo |

No model, labels, cutoff, or historical metrics are changed. No personal identifiers, patient images, private credentials, or row-level outputs are added. Reuse of course material requires the instructor's approval and applicable dataset rights.
