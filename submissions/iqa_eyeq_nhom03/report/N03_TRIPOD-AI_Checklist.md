---
title: "TRIPOD+AI checklist — Group N03, Fundus Image Quality Assessment on EyeQ"
subtitle: "ET4248 Machine Learning in Healthcare — report v2 (20 December 2026)"
---

**Guideline.** TRIPOD+AI: Collins G.S. et al., *BMJ* 2024;385:e078378, doi:10.1136/bmj-2023-078378. The item wording below is paraphrased; the official checklist is the reference.

**Study type.** This is a **development** study of a diagnostic prediction model. The model is an image-gradeability gate: given one fundus photograph at acquisition time, it predicts Good, Usable or Reject. We also do internal validation on a held-out, patient-disjoint test set (D) and an **external evaluation** on DRIMDB (E).

**Where things are reported.** "Report §" refers to section headings of *N03_Fundus_IQA_IEEE* (v2). "Datasheet" is *N03_Datasheet_EyeQ*. "Repo" is the GitHub repository and its notebooks E1–E7.

**Status key.** ✔ = reported. ◐ = partly reported or limited by the data. N/A = not applicable, with the reason given.

| Item | Topic (paraphrased) | D/E | Status | Where / how addressed |
|---|---|---|---|---|
| 1 | Title names the study as developing/evaluating a prediction model, the population and the outcome | D;E | ◐ | The title names the fundus gradeability task, the model and EyeQ. It does not say "development and validation" explicitly. |
| 2 | Abstract follows TRIPOD+AI for Abstracts | D;E | ◐ | Abstract: objective, data, model, main results with numbers, external validation and limitation. No registration or funding line (neither exists). |
| 3a | Healthcare context and rationale, existing models | D;E | ✔ | Report §I-A (clinical motivation, Reject leakage) and §I-B (related work: MCF-Net, FGR-Net, VISTA and others). |
| 3b | Target population, intended purpose in the care pathway, intended users | D;E | ✔ | §I-A: a gate placed after acquisition and before automated DR grading. Users are screening staff and camera operators, who retake rejected images. |
| 3c | Known health inequalities between sociodemographic groups | D;E | ◐ | Not discussed beyond noting that EyeQ has no demographic metadata (§IV-B, Datasheet §7). |
| 4 | Objectives; development and/or validation | D;E | ✔ | §I-C (contributions): development, internal validation and external evaluation. |
| 5a | Data sources for development and evaluation; representativeness | D;E | ✔ | §II-A; Datasheet §1–3. EyeQ (EyePACS, US screening) is used for development and test; DRIMDB for external evaluation. Representativeness is limited (Datasheet §5, §7). |
| 5b | Dates of data collection | D;E | N/A | Not documented in the public EyeQ/DRIMDB releases (Datasheet §3). |
| 6a | Setting, number and location of centres | D;E | ◐ | EyePACS is a multi-site US screening programme; the exact sites are not in the release (Datasheet §3). |
| 6b | Eligibility criteria | D;E | ✔ | All 28,792 EyeQ images with a matching file; none excluded (Datasheet §2, §4). |
| 6c | Treatments received | D;E | N/A | Image-quality outcome; treatment is irrelevant. |
| 7 | Pre-processing and quality checking; consistency across groups | D;E | ◐ | §II-A, Datasheet §4: resizing, geometric augmentation, zero-leakage assertion. Consistency across groups cannot be checked (no group labels). |
| 8a | Outcome definition, time horizon, how assessed | D;E | ✔ | §I-A, §II-A: EyeQ 3-level quality label, assessed on the image at acquisition (no time horizon; diagnostic setting). |
| 8b | Qualifications of outcome assessors (subjective outcome) | D;E | ◐ | Grading by the EyeQ authors; the release does not state graders or agreement (Datasheet §2). |
| 8c | Blinding of outcome assessment | D;E | N/A | Labels were made by the dataset authors before and independently of our models. |
| 9a | How initial predictors were chosen | D | ✔ | Deep models use image pixels. The E7 logistic regression uses 26 classical quality features, chosen before seeing test results (§II-I). |
| 9b | Definition and measurement of each predictor | D;E | ✔ | §II-I lists all feature groups; the E7 notebook defines each feature in code (`image_features`). |
| 9c | Qualifications for subjective predictor measurement | D;E | N/A | All predictors are computed automatically. |
| 10 | Study size and its adequacy | D;E | ◐ | All available data were used: 11,281 train, 1,262 validation, 16,249 test (3,220 Reject). Precision is shown by bootstrap CIs. No formal sample-size calculation. |
| 11 | Missing data handling | D;E | ✔ | No missing labels or images (0 unmatched rows). The E7 notebook asserts no NaN features (Datasheet §2). |
| 12a | Data partitioning | D | ✔ | §II-B, Table I: official test split plus a 10 % patient-level validation split from training, seed 42, with an asserted zero patient overlap. |
| 12b | Predictor handling (scaling, transformation) | D | ✔ | Images resized and normalised (§II-A). E7 features standardised, log transforms for heavy-tailed sharpness (§II-I). |
| 12c | Model type, building, hyper-parameter tuning, internal validation | D | ✔ | §II-C to §II-F (FGR-Net, joint loss, Adam, early stopping on validation macro-F1); §II-I (logistic regression, C chosen on validation); §III-K (E6). |
| 12d | Heterogeneity across clusters | D;E | N/A | No centre or cluster labels; the patient is handled as a group in the split (§II-B). |
| 12e | Performance measures and rationale | D;E | ✔ | §II-G, §II-K: macro-F1, per-class sensitivity, Reject leakage, Usable blocked, ECE, AURC, AUC; bootstrap and paired bootstrap. |
| 12f | Model updating after evaluation | E | ✔ | No updating on test data. On DRIMDB the frozen model and in-domain T were used (§III-J); target-domain recalibration is future work. |
| 12g | How predictions were calculated for evaluation | E | ✔ | §II-H: temperature-scaled softmax, then the asymmetric rule (Eq. 6), with τ fixed on validation (Eq. 7). |
| 13 | Class imbalance methods and recalibration | D;E | ✔ | Inverse-frequency class weights (§II-E); balanced weights in E7; temperature scaling (§II-F). The focal-loss variant is reported as a negative result (§III-G). |
| 14 | Fairness approaches | D;E | ◐ | Cannot be assessed: no sociodemographic or device labels. Stated as a limitation (§IV-B, Conclusion, Datasheet §7). |
| 15 | Model output and how thresholds were set | D | ✔ | 3-class probabilities; Reject if p_R ≥ τ. τ = 0.37 was chosen on validation by a pre-set recall target of 0.80 (§II-H). |
| 16 | Differences between development and evaluation data | D;E | ✔ | §II-A, §III-J: DRIMDB uses a different camera and binary labels; the label mapping is given. |
| 17 | Ethics approval and consent | D;E | ◐ | Secondary analysis of public de-identified data; no new collection (Datasheet §3). No ethics body was involved. |
| 18a | Funding | D;E | ✔ | No funding (Datasheet §1). |
| 18b | Conflicts of interest | D;E | ◐ | None; to be stated in the final PDF footer if required by the course. |
| 18c | Protocol availability | D;E | N/A | No pre-registered protocol (course project). The experiment plan is in the repo README. |
| 18d | Registration | D;E | N/A | Not registered (course project). |
| 18e | Data availability | D;E | ✔ | §IV-B, Datasheet §6: EyeQ is public (labels on GitHub, images via Kaggle EyePACS); we redistribute no images. |
| 18f | Code availability | D;E | ✔ | §IV-B: all notebooks E1–E7 and result files are in the GitHub repo. |
| 19 | Patient and public involvement | D;E | ✔ | None (course project); stated here. |
| 20a | Participant flow and outcome counts | D;E | ✔ | Table I (images, patients and class counts per subset). |
| 20b | Characteristics overall and by source | D;E | ◐ | Class counts per subset (Table I); no demographics available. DRIMDB counts in §III-J. |
| 20c | Comparison of evaluation vs development distributions | E | ◐ | DRIMDB class balance and camera difference reported (§III-J); no feature-level comparison. |
| 21 | Numbers of participants and events in each analysis | D;E | ✔ | Table I; test 16,249 images with 3,220 Reject; DRIMDB 651 images with 275 bad. |
| 22 | Full model specification / access | D | ✔ | Architectures in §II-C and §III-K; the E7 coefficients are saved (`e7_lr_coefficients.csv`); the code reproduces all models. |
| 23a | Performance with CIs, incl. key subgroups | D;E | ◐ | CIs for macro-F1, AUC and paired differences are reported. Subgroups by class (per-class sensitivity, Tables II, IV, V); sociodemographic subgroups are not possible. |
| 23b | Heterogeneity across clusters | D;E | N/A | No cluster labels. |
| 24 | Model updating results | E | N/A | No updating performed. |
| 25 | Interpretation, incl. fairness, vs previous studies | D;E | ✔ | §III-I (comparison with the literature and why it is not directly comparable); Grad-CAM error analysis §III-F; Discussion §IV-A; Conclusion. |
| 26 | Limitations | D;E | ✔ | §III-J (calibration collapse), §III-K (single seed, multiple comparisons), Conclusion (no demographic data). |
| 27a | Handling of poor-quality or missing input | D | ✔ | This *is* the model's purpose: Reject images are routed to re-acquisition (§II-C, §II-H). |
| 27b | User interaction and expertise required | D | ◐ | The gate runs automatically; the operator only retakes flagged images. No user study was done. |
| 27c | Next steps for applicability | D;E | ✔ | Conclusion: target-domain recalibration, multi-seed confirmation of E6, local validation before clinical use. |

**Summary.** 29 of the 52 sub-items are fully reported, 14 are partly reported (mostly because EyeQ has no demographic, device or site metadata), and 9 are not applicable. Gaps that remain open and are stated in the report:

- fairness across sociodemographic groups (item 14);
- subgroup performance (item 23a);
- dates and sites of data collection (items 5b, 6a);
- grader qualifications (item 8b).
