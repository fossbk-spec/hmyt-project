# N12 M4 model card

**Model:** ConvNeXt-Tiny + ResNet-RS50 hybrid, binary glaucoma classification. M4 submission, 3adde6f; separate from the later F0 research experiments and from KT2 U-Net. Training: 5 development folds, 30 epochs, 384 crops, EMA, TTA, seed 42. The notebook exposes single-backbone configurations but their comparative outcomes are not available.

**Intended use:** research and coursework, only images similar to evaluated REFUGE crops. Not qualified for diagnosis, independent screening or risk-based treatment. The output is an image-model score, not a measured cup-to-disc ratio, clinical probability, or segmentation mask. Quality rejection, preprocessing parity and prospective clinical evaluation are required before any patient-facing use.

**Evaluation:** 800 image-level development OOF (80 positives), pooled AUC 0.94890625, AP 0.86776548, Youden score-selected threshold 0.0427973084; TP 71, FN 9, FP 22, TN 698. Sensitivity 88.75%, specificity 96.94%. Original report CI ROC-AUC 0.910–0.980. New conditional image-level fixed-score bootstrap and reliability bins are available in src/m4_oof_audit_aggregate.json; no new training or calibration fit. Final-fold AUC and per-epoch validation AUC must not be mixed. Stratification by camera and label; patient/eye grouping unknown. No labelled test, external test, clinical calibration or subgroup fairness evidence.

**Error types:** False negatives can delay review; false positives may trigger unnecessary referrals. These are possible consequences, not chart-confirmed causes. Specific anatomical causes require real image review, which has not been done here; no synthetic attribution is represented as a patient example.

**Explainability:** guarded gradient saliency implementation provided but real M4 case replay and physiological interpretation remain unverified. No Grad-CAM claims for patient uploads. Later F0/synthetic explanations cannot establish M4 explanation validity.

**Scope gap:** Registered topic 2.3 expects predicted OD/OC masks and automatic vCDR. This classifier does not meet that endpoint. Historical KT2 RIM-ONE DL segmentation is separately referenced; it does not turn the hybrid into a segmentation model. For complete topic compliance, obtain instructor approval for scope change or complete segmentation and CDR error evaluation on an appropriate locked cohort.
