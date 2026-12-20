---
title: "Datasheet: EyeQ as used in project N03 (Fundus Image Quality Assessment)"
subtitle: "ET4248 Machine Learning in Healthcare — Group N03 (20233761, 20233768, 20233774)"
date: "Version 1.0 — 20 December 2026"
---

This datasheet follows the question structure of *Datasheets for Datasets* (Gebru et al., Commun. ACM 64(12):86–92, 2021, doi:10.1145/3458723). It describes the public EyeQ dataset **and the exact way project N03 used it**. Where the original release does not document something, we say so instead of guessing.

# 1. Motivation

**For what purpose was the dataset created?**
EyeQ was released with the MCF-Net paper (Fu et al., MICCAI 2019, doi:10.1007/978-3-030-32239-7_6) as a benchmark for retinal image quality assessment. Each colour fundus photograph is labelled as Good, Usable or Reject.

**Why do we use it?**
Our task is a *quality gate* placed before an automated diagnostic model. The gate must stop ungradable (Reject) fundus images. EyeQ is the largest public dataset with three-level quality labels, and its official train/test partition is the reference used by MCF-Net, FGR-Net and VISTA.

**Who created it and who funded it?**
The quality labels were created by the MCF-Net authors (Fu et al.). The images come from EyePACS and were distributed through the Kaggle *Diabetic Retinopathy Detection* competition. Funding for the original collection is described in those sources, not by us. Project N03 received no funding.

# 2. Composition

**What does each instance represent?**
One instance is one colour fundus photograph of one eye of one patient. Labels:

- `quality`: 0 = Good, 1 = Usable, 2 = Reject (the target).
- `DR_grade`: 0–4, inherited from EyePACS. We did not use it.
- `split`: official train or test.

**How many instances are there?**
There are 28,792 images: Good 16,818 (58.4 %), Usable 6,434 (22.3 %) and Reject 5,540 (19.2 %). Officially, 12,543 images are in train and 16,249 in test.

**Split used by N03 (patient-level, zero leakage):**

| Subset | Images | Patients | Good | Usable | Reject |
|---|---:|---:|---:|---:|---:|
| Train | 11,281 | 7,752 | 7,480 | 1,694 | 2,107 |
| Validation | 1,262 | 862 | 867 | 182 | 213 |
| Test (official) | 16,249 | 12,048 | 8,471 | 4,558 | 3,220 |

- The validation set is 10 % of the training **patients**, drawn with GroupShuffleSplit (seed 42).
- No patient appears in two subsets. The code asserts this at run time, and the check is logged as "ZERO-LEAKAGE CHECK … PASS".
- The patient ID is parsed from the file name (`10009_left` → `10009`).

**Is any information missing?**
Every label row matched an image file (0 unmatched rows). The release has no demographic fields (age, sex, ethnicity), no camera model and no acquisition site per image. We therefore cannot check performance by subgroup (see Section 7).

**Does the dataset contain confidential or identifying data?**
The images are de-identified retinal photographs from a public competition. File names contain only a numeric ID and the eye side. Note that a retinal image is a biometric in principle. We did not attempt any re-identification and do not redistribute the images.

**Are there recommended data splits?**
Yes, the official train/test split. We use it unchanged for the test set. Because a patient contributes up to two images, **any validation split must be made by patient**. We do this.

**Known label noise or ambiguity.**
The Good/Usable boundary is subjective. In our error analysis (Grad-CAM), several Reject images that the model called Good look visually normal. The public release does not state who graded the images or how many graders did so, and we could not verify inter-rater agreement.

# 3. Collection process

**How was the data acquired?**
The EyePACS screening programme acquired the images in routine diabetic-retinopathy screening. Many sites, cameras and operators were involved, and resolution varies across images. The original competition images can be several thousand pixels wide.

**Over what timeframe?**
Not documented in the EyeQ release.

**Was consent obtained? Was there ethical review?**
This was handled by the original data providers (EyePACS / Kaggle competition terms). N03 used only the public, de-identified release and collected no new data. No ethics approval was required for this secondary analysis within a course project.

# 4. Preprocessing, cleaning and labelling done by N03

- **Image copy:** a 512 × 512 resized copy of the EyeQ images (`eyeq_512.zip`, about 1.4 GB) on the team Drive, with a label CSV `eyeq_labels.csv` (columns `image, quality, DR_grade, split, cls`). In every notebook the zip is copied to local disk and extracted once, because reading many small files from Google Drive is slow.
- **Model input size:**
  - FGR-Net (E1–E5): resized to 480 × 480.
  - E6 multi-view models: 448 × 448.
  - E7 logistic regression: features computed at 512 × 512.
- **Augmentation (training only):**
  - E1: flips, rotation and a mild colour jitter.
  - E6: geometric only (flips, ±15° rotation, small translation). Brightness, contrast and blur are not changed, because these *are* the quality signal.
- **E6 views:** RGB, HSV and LAB, plus a high-pass map of the LAB lightness channel, all computed from the same augmented image.
- **No images were removed or relabelled.** Class imbalance is handled by class-weighted loss, not by resampling.

# 5. Uses

**Tasks in this project:**

| Code | Experiment |
|---|---|
| E1 | 3-class quality classification (FGR-Net reproduction) |
| E2 | Calibration (temperature scaling) |
| E3 | Selective prediction |
| E5a | Asymmetric Reject threshold |
| E5b | Focal-loss ablation |
| E6 | Multi-colour-space ablation |
| E7 | Logistic-regression baseline |

E4 uses DRIMDB for external validation (see below).

**What should the dataset *not* be used for?**

- Diagnosis of diabetic retinopathy from our quality model.
- Claims about performance in populations, cameras or settings that are not represented. EyePACS is a US screening population, so it is not representative of Vietnamese clinics without local validation.
- Commercial use. EyeQ is released for non-commercial use only.

**Could the composition cause harm?**
Yes, if the model is deployed where image quality looks different. On DRIMDB (E4), calibration collapsed: ECE rose from 0.011 to 0.266. A gate that is miscalibrated in a new clinic could let ungradable images through. Local recalibration is required before any use.

# 6. Distribution and licence

- **Source:** EyeQ labels from github.com/HzFu/EyeQ. Images from the Kaggle *diabetic-retinopathy-detection* competition (EyePACS).
- **Licence:** the EyeQ release states CC BY-NC-SA 4.0, non-commercial use only. Image use is bound by the Kaggle competition terms.
- **What N03 redistributes:** we do **not** redistribute images. Our GitHub repository contains only code, result JSON/CSV files and a link file (`EyeQ_dataset_link.txt`). Users must download EyeQ themselves.
- **Secrets:** API tokens (for example `kaggle.json`) must never be committed. The repository's `.gitignore` excludes them.

# 7. Known limitations and bias

- No demographic or device metadata, so **fairness across sociodemographic groups cannot be assessed** (TRIPOD+AI item 14). We state this as a limitation instead of claiming fairness.
- There is a single source population (EyePACS, US screening).
- The external test set (DRIMDB, 651 images: 376 good, 275 bad) is small and may contain augmented copies, so the E4 estimates are indicative only.
- Label subjectivity at the Good/Usable boundary limits the achievable macro-F1.

# 8. Maintenance

The original dataset is maintained by its authors (EyeQ GitHub repository). This datasheet and the N03 split code are maintained by Group N03 in the project repository. To reproduce, run notebook E1, cells 3–4: the split is deterministic given seed 42 and `VAL_FRAC = 0.10`.

# External validation dataset (E4): DRIMDB

DRIMDB (Şevik et al., J. Biomed. Opt. 19(4):046006, 2014, doi:10.1117/1.JBO.19.4.046006) is a fundus image set acquired with a different camera, labelled good or bad.

- **Mapping:** good → gradable, bad → ungradable (a binary task).
- **Size as distributed:** 651 images (376 good, 275 bad). The original paper reports about 216 images, so the distributed copy may include augmented images.
- **Use:** we used it only for evaluation. It was never used for training or threshold selection.
