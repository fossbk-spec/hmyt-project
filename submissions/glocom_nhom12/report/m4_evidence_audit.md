# Reproducibility addendum — archived M4 evaluation (29 December 2026)

This addendum leaves original PDF/Word and original score JSON unchanged. Results are recomputed from the archived 800-image M4 OOF CSV, not the later F0 pipeline. No image or challenge-test file was opened and no training, threshold selection or post-hoc calibration was performed. The original fixed cutoff 0.0427973084151744 is replayed by the existing evaluator; it was originally chosen on the OOF, not independently validated.

| Evidence | Verified result |
|---|---|
| Development image identifiers | 800 unique, 80 positive |
| Five stratified folds | Each 640 train,160 validation; 64/16 positive; zero exact image ID overlap; each row held out once |
| ROC-AUC | 0.94890625 (new 2000-draw stratified bootstrap CI 0.908186–0.979934) |
| Average precision | 0.86776548 (CI 0.799644–0.930582) |
| Brier score | 0.02925761 (CI 0.020267–0.038347) |
| ECE 10 equal-width bins | 0.01572900 |
| Log loss | 0.11854685 |
| Confusion TP/FN/FP/TN | 71/9/22/698 |

These intervals are conditional on fixed archived scores, resampled independently at the image level within reference label, not patient-level or training uncertainty. Original M4 AUC interval 0.910–0.980 remains unchanged. Brier/ECE are descriptive internal calibration diagnostics, not validation of clinical probabilities. Many bins are sparse. The audit cannot establish patient or eye independence, pixel duplicates, or correct historical crop generation.

## Training evidence
Original epoch CSVs were recovered from the group's 26 November backup (fold0–fold4, 30 epochs each), not recreated. See src/history and TensorBoard replay. Earlier 5fold_metrics_comparison.csv used a rounded threshold 0.0428; the archive's official exact threshold 0.0427973084151744 changes one fold-1 sensitivity calculation. Do not substitute the rounded table for the M4 JSON. History metrics are EMA validation metrics without final TTA; final OOF differs by protocol.

## Scope alignment
The historical KT2 report (fork gd7-ieee-paper, commit 087d5a6c6071ece04ecae570297cd7f655624304, report/bai_kiem_tra/kiem_tra_lan_2.md) documents a separate U-Net segmentation on RIM-ONE DL (271 train + 68 validation + 146 test; 485 total cases). Reported optic disc Dice 89.05%; optic cup Dice 46.25%. This prior result is historical (not rerun here); lower optic cup Dice is consistent with greater boundary ambiguity, but no causal error analysis is established. Corresponding IoU per structure and predicted-mask vCDR MAE are not available and cannot be reconstructed from these mean Dice values or image classifier scores. The registered topic 2.3 still requires an actual automatic disc/cup segmentation evaluation and vCDR error comparison; no claim of compliance is made. Do not transfer these RIM-ONE Dice values to REFUGE. The class-prior comparator is not a backbone ablation; the latter remains not run. No verified patient-case Grad-CAM or complete clinical error XAI analysis.
