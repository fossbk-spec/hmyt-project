# Hybrid Fundus Glaucoma Classification and Reference vCDR Analysis on REFUGE

The classifier predicts binary REFUGE labels from prepared RGB fundus crops, fusing ConvNeXt-Tiny and ResNet-RS50 features. Reference-mask vCDR is a separate descriptive analysis (medians 0.4494 and 0.6485 for negative and positive images), not an input, model-generated estimate or validated diagnostic cutoff.

## Literature review

See the [13-study literature matrix](literature_matrix.md) for primary-source quantitative results, anatomical interpretability and comparison limitations.

## Methods and controls

- REFUGE: 400 Zeiss + 400 Canon images comprise the labelled development set; a further 400 Canon challenge-test images were scored without locally available labels. The unit of analysis is the photograph. Five joint label/source-stratified development folds (seed 42), 640 train / 160 held out per fold, form 800 OOF scores. Patient/eye and near-duplicate separation cannot be certified.
- Prepared crops are resized to 384×384; luminance CLAHE and ImageNet normalization are used. Random augmentation and positive oversampling are confined to training. Upstream crop generation was not independently reconstructed.
- Pretrained ConvNeXt-Tiny (768 features) and ResNet-RS50 (2,048 features) are normalized and joined; dropout and a linear head output one logit. AdamW for 30 epochs, final EMA and test-time averaging of four views. Matched comparator: fold-fitted class-prior baseline.

## Results

| Measure | Hybrid OOF |
|---|---:|
| Pooled ROC-AUC (95% bootstrap CI) | 0.9489 (0.910–0.980) |
| Fold ROC-AUC, mean ± SD | 0.9369 ± 0.0510 |
| Average precision (AP) | 0.8678 |
| Sensitivity and specificity | 88.75% and 96.94% |
| Precision and positive-class F1 | 76.34% and 82.08% |
| Accuracy | 96.13% |

Full-precision Youden cutoff, chosen and measured on the same OOF cohort: TP 71, FN 9, FP 22, TN 698. AP is the weighted precision–recall summary, not trapezoidal PR-AUC. Camera-specific AUCs: Zeiss 0.9253 and Canon 0.9664; both are internal strata with both sources represented in training. Benchmark values in the Word report are contextual (different challenge sample and decision rule). The matched class-prior baseline achieved AUC 0.5000 and AP 0.1000. See [aggregate outputs](../src/verified_metrics_summary.json).

## Limits and next study

No independent labelled test result, OD/OC segmentation Dice or IoU, automatic vCDR agreement, clinical calibration, Grad-CAM or single-backbone ablation is claimed. The missing patient/eye linkage and same-cohort cutoff prevent a confirmatory operating-performance claim. A follow-up should lock the threshold on development data and evaluate on independently labelled patient-separated data. Results are for coursework, not clinical deployment.

## Data access and AI disclosure

REFUGE data reuse follows organizer access and citation terms; see [data access](../data/README.md). No patient-level data are in this repository. [AI-use disclosure](../docs/ai_disclosure_log.md) describes assistance with reporting, artifact organization and metric verification. See [sources](../references/README.md) for the literature and reporting standards.
