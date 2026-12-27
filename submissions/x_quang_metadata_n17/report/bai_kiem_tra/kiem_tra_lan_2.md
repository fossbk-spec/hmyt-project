# Progress Test 2 — n17 — x_quang_metadata

- Project: **CheXchoNet Cardiac Structure Screening based on Machine learning and deep learning**.
- Fork: https://github.com/pthaianh2006-rgb/hmyt-project · Branch: `gd5-proposed-model`.
- Updated: 11 November 2026. This is the extended-submission version.
- Members: **202414865, 202414821, 202414845**. Completed work is attributed to the group; individual historical contributions have not been recorded. Proposed responsibilities for the remaining work appear in B4.

We develop an examination-level model for the CheXchoNet composite label, severe left ventricular hypertrophy (SLVH) or a dilated left ventricle (DLV). Metadata ML and image DL produce separate scores, which logistic regression combines. The current fusion export has F2 **0.5258** and AUROC **0.7413**. These retrospective results do not establish clinical benefit or a diagnosis of heart failure.

All repository paths below are relative to `submissions/x_quang_metadata_n17/`. Literature results belong to their original studies; our results are identified separately.

## A. Literature review and research gaps

### A1. Search strategy

The search was updated on **11 November 2026**. This is a targeted project review, not an exhaustive systematic review. PubMed queries, returned identifiers and screening decisions are retained in [the search receipt](../results/exam2_search_receipt.json).

| Source | Keywords / query | Year range | No. of hits | No. kept |
|---|---|---|---|---|
| PubMed ESearch | `(chest radiograph* OR chest x-ray*) AND (left ventricular OR metadata) AND (deep learning OR multimodal)`, restricted to Title/Abstract | 2021–2026 | 31; title screening performed | 4: #1–4 |
| PubMed ESearch, targeted verification | Exact DOI OR-query for nine previously identified cardiac screening, fusion, bias, calibration and reporting papers; full query in receipt | 2018–2025 | 9 | 8: #1, #6–12; Attia 2019 excluded from the final matrix to limit ECG-only background |
| arXiv, direct record | `2509.12287`, MetaCheX | 2025 | 1 direct record | 1: #5 |

The two PubMed batches overlap on #1. Thus, **12 distinct papers** are retained: `4 + 8 - 1 + 1`. Current clinical studies are prioritised; older methodological papers are retained where they directly inform fusion, generalisation or calibration.

Inclusion / exclusion criteria:

- Include original cardiac CXR studies, image–metadata fusion, clinically relevant bias/generalisation studies, and the reporting/appraisal methods needed for this project.
- Require a verifiable DOI or primary-source link. Label preprints and distinguish abstract-level review from full-text review.
- Exclude unrelated disease/modality studies from the main comparison. One ECG trial is retained specifically to distinguish predictive accuracy from clinical impact.
- Do not pool results across different labels, prevalence, institutions, splits or metrics. Do not treat software documentation or the dataset landing page as additional research papers.

### A2. Literature matrix

| # | Paper (authors, year) | DOI / link | Dataset (n, source) | Method | Main result (metric, value) | External validation? | Main limitation |
|---|---|---|---|---|---|---|---|
| 1 | Bhave et al. (2024), *Deep learning to detect left ventricular structural abnormalities in chest X-rays* | [10.1093/eurheartj/ehad782](https://doi.org/10.1093/eurheartj/ehad782) | CUIMC: 71,589 CXRs, 24,689 patients; Stanford: 8,003 CXRs, 4,657 patients | DenseNet-121, age/sex and echo-measurement estimation | Composite AUROC 0.80 (95% CI 0.78–0.83) internally; 0.76 (0.75–0.77) externally; Figs 2–3 | Yes, Stanford | Selected PA/echo cohort; label timing mismatch; not a prospective benefit study |
| 2 | Pal, Chellappa and Umair (2025), *Encoding of Demographic and Anatomical Information in Chest X-Ray-Based Severe Left Ventricular Hypertrophy Classifiers* | [10.3390/biomedicines13092140](https://doi.org/10.3390/biomedicines13092140) | Balanced CheXchoNet subset: 11,190 train, 658 validation, 534 test CXRs; 6,021/361/310 patients | ResNet-18; frozen MAE-pretrained ViT; mutual-information analysis | ViT AUROC 0.816 (0.781–0.850), AUPRC 0.803 (0.755–0.849); Results/Table 1 | No independent-site evaluation reported | SLVH-only and balanced sampling; its AUPRC is not comparable with natural-prevalence composite AP |
| 3 | Ueda et al. (2023), *Artificial intelligence-based model to classify cardiac functions from chest radiographs* | [10.1016/S2589-7500(23)00107-3](https://doi.org/10.1016/S2589-7500(23)00107-3) | Four Japanese institutions: 22,551 paired examinations, 16,946 patients; external: 3,311 CXRs, 2,617 patients | Multitask deep learning for echo-defined cardiac function/valvular outcomes | External AUROC 0.92 (0.90–0.95) for the LVEF 40% cut-off; original abstract, Findings | Yes, a fourth institution | Retrospective; LVEF/valvular targets differ from our composite; abstract-level appraisal here |
| 4 | Hsiang et al. (2022), *Detection of Left Ventricular Systolic Dysfunction Using an Artificial Intelligence-Enabled Chest X-Ray* | [10.1016/j.cjca.2021.12.019](https://doi.org/10.1016/j.cjca.2021.12.019) | 90,547 CXR–LVEF records; 77,227 development and 13,320 validation; academic-centre outpatient source | CXR deep-learning classifier for LVEF ≤35% | Internal/external AUROC 0.888/0.867; original abstract, Results | Yes as described by authors; geographical independence not established from the abstract | External cohort size/site details not verified here; a different endpoint; prospective confirmation needed |
| 5 | He and Chen (2025), *Enhancing Radiographic Disease Detection with MetaCheX, a Context-Aware Multimodal Model* — preprint | [arXiv:2509.12287v1](https://arxiv.org/abs/2509.12287v1) | CheXpert Plus, described as 223,228 report–CXR pairs; actual experiment-specific split sizes not clearly supplied | CNN + metadata MLP; shared classification head | EfficientNet-B3 mean AUROC 0.85538 → 0.88205; PDF pp. 3–4, Table I | No independent-site validation reported | Preprint; thoracic labels rather than echo-derived composite; unclear split counts; no demonstrated clinical benefit |
| 6 | Huang et al. (2020), *Fusion of medical imaging and electronic health records using deep learning* | [10.1038/s41746-020-00341-z](https://doi.org/10.1038/s41746-020-00341-z) | 17 studies retained from 985 records; heterogeneous clinical datasets | Systematic review of early, joint and late fusion | Not applicable — no pooled performance estimate; heterogeneous outcomes prevented meta-analysis; Results/Discussion | Not applicable — review, not one externally tested model | Limited comparable evidence; some included studies lacked independent testing |
| 7 | Zech et al. (2018), *Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs* | [10.1371/journal.pmed.1002683](https://doi.org/10.1371/journal.pmed.1002683) | 158,323 frontal CXRs across NIH, Mount Sinai and Indiana | CNNs trained/tested across hospital systems | Joint-model internal AUROC 0.931 (0.927–0.936), external 0.815 (0.745–0.885); Results/Fig. 1/Table 2 | Yes, cross-hospital | Pneumonia endpoint; hospital/prevalence confounding; cannot transfer the numerical performance to our task |
| 8 | Seyyed-Kalantari et al. (2021), *Underdiagnosis bias of artificial intelligence algorithms applied to chest radiographs in under-served patient populations* | [10.1038/s41591-021-01595-0](https://doi.org/10.1038/s41591-021-01595-0) | MIMIC-CXR, CheXpert and ChestX-ray14; 707,626 images across source datasets | CXR classifiers with demographic/intersectional underdiagnosis analysis | No single scalar represents the result; subgroup underdiagnosis disparities reported in Results | Not equivalent to validation of one transported N17 model; multiple datasets analysed | Report-derived labels and context-specific demographic/insurance information |
| 9 | Yao et al. (2021), *Artificial intelligence-enabled electrocardiograms for identification of patients with low ejection fraction* | [10.1038/s41591-021-01335-4](https://doi.org/10.1038/s41591-021-01335-4) | EAGLE trial: 22,641 adults, 120 care teams, 45 clinics/hospitals | Cluster-randomised AI-ECG decision-support trial | New low-EF diagnosis: 2.1% intervention vs 1.6% control; OR 1.32 (1.01–1.61); original abstract | Not applicable — clinical-impact trial, rather than an external CXR accuracy study | ECG modality and EF ≤50% endpoint; the diagnosis-rate increase is not an AUROC improvement |
| 10 | Van Calster et al. (2019), *Calibration: the Achilles heel of predictive analytics* | [10.1186/s12916-019-1466-7](https://doi.org/10.1186/s12916-019-1466-7) | Not applicable — methodological article | Framework for assessing probability calibration | Not applicable — calibration guidance, not a new diagnostic accuracy estimate | Not applicable — methodological article | Does not provide a calibrated model or calibration results for N17 |
| 11 | Collins et al. (2024), *TRIPOD+AI statement* | [10.1136/bmj-2023-078378](https://doi.org/10.1136/bmj-2023-078378) | Not applicable — reporting-guideline development | Harmonised guidance for prediction-model reporting | 27 main checklist items; Table 2 | Not applicable — reporting guideline | Reporting completeness does not establish low bias or clinical usefulness |
| 12 | Moons et al. (2025), *PROBAST+AI* | [10.1136/bmj-2024-082505](https://doi.org/10.1136/bmj-2024-082505) | Not applicable — appraisal-tool development | Quality, bias and applicability assessment | Four domains for structured appraisal; no new model AUROC | Not applicable — appraisal tool | Requires justified judgments; not a numeric accuracy score or an automatic certification |

Numerical results in #3, #4 and #9 were checked against original PubMed abstracts. #1, #2, #5–8 and #10–12 were checked against accessible primary full texts or official records. Verification metadata and source locators are recorded in [exam2_literature_sources.json](../results/exam2_literature_sources.json).

### A3. Research gaps

| ID | Gap | Evidence (# in A2) | How our project addresses it |
|---|---|---|---|
| G1 | Metadata may add information, but the gain depends on the task and fusion design. | #1, #5, #6 | Compare metadata-only, image-only and late-fusion scores. Current fusion AP gain is small; a paired uncertainty analysis remains necessary. |
| G2 | Internal performance does not establish transportability. | #1, #3, #7 | Patient-disjoint evaluation is implemented. An external/temporal evaluation is planned; it has not been completed. |
| G3 | Strong ranking or balanced-set AUPRC does not establish calibrated probabilities or manageable referral volume. | #2, #9, #10 | Retain natural-prevalence evaluation; report precision alongside recall/F2; add calibration and workload-constrained thresholds next. |
| G4 | Devices and demographics can encode shortcuts or uneven errors. | #2, #8 | Keep echo measurements out of the predictors. Device ablation, subgroup evaluation and image explanations are planned, not claimed as existing results. |

### A4. PROBAST+AI appraisal of the most important paper in A2

**Paper #1** supplies our dataset and target. These are preliminary domain judgments based on its main text, not a completed signalling-question certification.

| Domain | Risk of bias | Justification (short quotation and source location) |
|---|---|---|
| Participants and data sources | High for population-wide screening | “within 1 year of an echocardiogram” selects an investigated PA-film cohort; Results/cohort construction. |
| Predictors | Low for direct incorporation | “single CXR, age, and sex” excludes the label-defining echo measurements; Model performance. |
| Outcome | Unclear | “SLVH and DLV” use echo-based labels; the pairing interval permits temporal mismatch; Methods. |
| Analysis | Unclear overall | “one CXR per patient” sensitivity analysis and patient partitions help; cluster-bootstrap details require supplementary review; Model evaluation. |

Applicability: close target/modality match, but a referred US cohort does not establish general-population, portable-AP or Vietnamese performance. The corresponding evidence is in [the main paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11156488/).

## B. Results and timeline

### B1. Current results

AP denotes `average_precision_score`, not trapezoidal integration of the precision–recall curve. The notebook selects the metadata model by validation AP and thresholds by validation F2. F2 is the reported recall-oriented operating-point measure. **No 95% CIs are available for our current scores.**

| Model | Evaluation set (split method, n) | Main metric (value, 95% CI if available) | Secondary metrics | Source of numbers |
|---|---|---|---|---|
| Baseline 1 — metadata Logistic Regression, M2 | Local patient-disjoint validation: 10,970 CXRs, 3,703 patients; not a final-test result | F2 0.5004; CI not available | AP 0.2377; AUROC 0.6476; precision 0.1702; recall 0.9720; threshold 0.40 | [validation_metrics.csv](../results/validation_metrics.csv), `model=Logistic Regression`; [validation_receipt.json](../results/validation_receipt.json), `validation_results` |
| Baseline 2 — metadata HistGradientBoosting, selected ML branch | Supplied Colab test aggregate; intended patient-disjoint test partition; exact executed cohort not recorded in export | F2 0.4540; CI not available | AP 0.1919; AUROC 0.6059; precision 0.1427; recall 0.9986; threshold 0.07 | [test_metrics.csv](../results/test_metrics.csv), `model=ML: HistGradientBoosting` |
| Image-only comparator — EfficientNet-B0 | Same Colab aggregate evaluation as the fusion row; executed test n unverified | F2 0.5093; CI not available | AP 0.3141; AUROC 0.7381; precision 0.2425; recall 0.7025; threshold 0.555 | [test_metrics.csv](../results/test_metrics.csv), `model=DL: EfficientNet-B0` |
| Proposed model — ML-supported DL late fusion, M3 | Same Colab aggregate evaluation; executed test n unverified | **F2 0.5258**; CI not available | AP 0.3172; AUROC 0.7413; precision 0.2309; recall 0.7727; threshold 0.43 | [test_metrics.csv](../results/test_metrics.csv), `model=Fusion: ML supports DL`; [selected_thresholds.json](../results/selected_thresholds.json) |

The local manifest contains **50,233/10,970/10,386 images** and **17,282/3,703/3,704 patients** in train/validation/test. The last counts describe the audited manifest, not a verified Colab evaluation receipt: the test export omits cohort size, patient keys and prediction rows. See [data_audit.json](../results/data_audit.json) and [colab_results_receipt.json](../results/colab_results_receipt.json). We therefore do not silently assign `n=10,386` to the measured Colab test results.

The source notebook is [N17_CheXchoNet_ML_Support_DL_Colab.ipynb](../src/N17_CheXchoNet_ML_Support_DL_Colab.ipynb), sections 3–6. Its saved cells are unexecuted; the CSV/JSON exports are the available numerical evidence. Training history records four epochs, with validation AP peaking at **0.4274 in epoch 1** and decreasing to **0.3841 in epoch 4**. The checkpoint actually loaded for evaluation is not independently verified.

### B2. Ablation (Milestone 3)

These are **modality comparisons from the supplied run**, not controlled retraining or fixed-specificity ablations. Differences are comparator minus full fusion; calculations are reproduced in [exam2_result_summary.json](../results/exam2_result_summary.json).

| Configuration (component removed / changed) | Main metric | Difference vs full model | Source |
|---|---|---|---|
| Full fusion | F2 0.5258; AP 0.3172 | Reference | `test_metrics.csv`, fusion row |
| Remove metadata branch: image-only DL | F2 0.5093; AP 0.3141 | ΔF2 −0.01649; ΔAP −0.00302 | Same CSV, DL row |
| Remove image branch: metadata-only ML | F2 0.4540; AP 0.1919 | ΔF2 −0.07187; ΔAP −0.12528 | Same CSV, ML row |
| Remove transplant/device metadata; retrain using age/sex only | Not run | Not applicable — no measured result | Planned in B4; no output exists |

Fusion raises recall by **7.01 percentage points** versus DL, but lowers precision by **1.17 points**. Different thresholds contribute to this trade-off. No statistical significance or improved calibration is inferred.

### B3. Comparison with the literature

- **#1:** its internal composite AUROC is 0.80, compared with our 0.7413. The original 90/5/5 partition, architecture and preprocessing differ from our 70/15/15 pipeline. This is not a matched benchmark or proof that the difference is significant.
- **#2:** its ViT reports AUROC 0.816 and AUPRC 0.803 for SLVH on a balanced subset. We predict SLVH-or-DLV at approximately 13.8% overall image prevalence. Both the target and prevalence differ, making a direct AP ranking invalid.
- **#5:** MetaCheX reports mean AUROC 0.88205 on thoracic tasks with EfficientNet-B3 and a metadata MLP. It uses different labels, dataset, backbone and fusion. We use a binary echo-derived target and logistic late fusion. Its number is contextual evidence, not a target score we claim to reproduce.

### B4. Timeline to completion

Dates below are **proposed remaining-work dates**, not backdated completion claims. Individual future assignments are proposed for team agreement; no past role or contribution percentage is invented.

| Task | Owner (student ID / role) | Milestone | Planned date | Status and evidence |
|---|---|---|---|---|
| Data audit, metadata baselines and current ML/DL/fusion comparison | N17 shared work | M3, week 10 | Evidence available by 1 Nov 2026 | Done for the aggregate evidence scope; `data_audit.json`, `validation_metrics.csv`, `test_metrics.csv` |
| Finish Exam 2 literature review and evidence mapping | Literature/report role; proposed 202414865 | M3 | 11–13 Nov 2026 | In progress until members review this file; search/source receipts supplied |
| Recover exact Colab split/runtime receipt, checkpoint hash and private predictions | Image-training role; proposed 202414845 | M3 | 13 Nov 2026 | Not started as a documented recovery step; required evidence absent from current package |
| Separate fusion fitting, calibration and threshold tuning using patient-level out-of-fold predictions or disjoint tuning subsets | ML/fusion role; proposed 202414821 | M4, week 12 | 18 Nov 2026 | Not started; current notebook reuses validation for fusion fitting and threshold choice |
| Reassess new models on an untouched evaluation cohort; add patient-bootstrap CIs, calibration curve/intercept/slope and Brier | Evaluation role; proposed 202414821 with 202414865 | M4 | 23 Nov 2026 | Not started; results depend on verified private predictions/new evaluation data |
| Device ablation, subgroup errors and Grad-CAM review | Image/evaluation roles; proposed 202414845 | M4 | 24 Nov 2026 | Not started; no subgroup/XAI output in current evidence |
| Assess access to an independent site or a justified temporal holdout | N17 with instructor | M4 | 24 Nov 2026 | Not started; do not substitute an unrelated CXR label dataset for external validation |
| Freeze final evidence, reporting checklist, slides and report | N17 shared review | Final, week 15 | 13 Dec 2026 | In progress; current report/slides exist but the listed analyses remain incomplete |

The existing test aggregates have already been viewed. They must not guide model tuning. A new independent evaluation set or a prospectively frozen evaluation plan is needed for claims about a revised model.

### B5. Risks / blockers / questions for the instructor

- The original Colab predictions, exact cohort receipt, checkpoint identity and environment are not in the submitted evidence. Without these, independent uncertainty/calibration analysis is blocked.
- Fusion fitting and threshold selection reuse validation observations. Validation performance is optimistic; a new fitting/evaluation protocol is required.
- Metadata is limited to demographics and transplant/device indicators. This dataset does **not** provide the blood laboratory panel originally discussed during project planning.
- Device flags may be extracted from radiology reports rather than contemporaneous structured records. Their availability at prediction time must be verified; otherwise omit them and retrain.
- Ask whether the class accepts an external-validation plan while matched echo-labelled external data are unavailable, and whether the custom `x_quang_metadata` topic requires a specific rubric mapping.

## C. Self-assessment against the FAIR, TRIPOD+AI, PROBAST+AI appendix

### C1. FAIR — data

| Item | Answer | Evidence |
|---|---|---|
| Source, version, download date; checksum of the training file | CheXchoNet 1.0.0; exact original download date was not logged. Local partition-manifest SHA256: `1a4546e113517ddcf546f6c0bf844f8374245d4220b0601d29570032ef6795d7`. This hashes the full split manifest, **not** the image archive or a train-only file; those training-data checksums remain missing. | [Official dataset DOI](https://doi.org/10.13026/kp08-ws25); `validation_receipt.json`; [exam2_provenance.json](../results/exam2_provenance.json), manifest rechecked 11 Nov 2026 |
| Licence / DUA; basis for being allowed to use the data | PhysioNet Restricted Health Data License/DUA 1.5.0. Registered access and the specified agreement are required. Availability online or possession of a ZIP is not evidence that every team member has permission. Retain each authorised user's access/DUA evidence privately; no sharing of credentials or restricted files. | [Official access terms](https://physionet.org/content/chexchonet/1.0.0/#access); local `LICENSE.txt` reviewed; provenance receipt identifies the licence |
| Datasheet: population, inclusion/exclusion criteria, definitions, units, limitations | Source: CUIMC PA CXR/echo records collected January 2013–August 2018. Our retained ages are 18–90 years. Inputs: age in years, sex category, three binary transplant/device indicators; identifiers are pairing keys, not predictors. Images are resized to 224×224. Echo wall thickness and LV diameter define labels and are excluded as inputs. Selection, pairing-time and population limitations remain. | `README.md`; `data_audit.json`; `src/chexchonet_pipeline_ml_support_dl.py:58–106`; A2 #1, cohort-construction section; B5 and C3. A separate complete dataset datasheet is still needed. |
| No patient identifiers | No patient rows, images, examination keys or per-patient predictions are included in this public package. De-identified `patient_id`/filename keys are used privately for pairing and split separation; they are not anonymous aggregate data and must remain protected. | `docs/data_and_evidence.md`; synthetic-only tests in `tests/test_pipeline.py`; public file inventory |

FAIR is not the same as unrestricted open data, subgroup fairness, or ethical approval. In this snapshot, documentation and provenance are partial; we do not certify full FAIR compliance.

### C2. Reporting guideline

- **Research question:** when an already acquired CXR and approved contemporaneous metadata are available, does adding a metadata ML score improve detection of the echo-defined SLVH-or-DLV composite over an image-only model?
- **Matching guideline:** **TRIPOD+AI**, because this study develops and internally evaluates a multivariable diagnostic prediction model. STARD-AI would match a dedicated diagnostic-accuracy study of a fixed index test; DECIDE-AI would match an early clinical deployment evaluation. Neither deployment nor a prospective clinical comparison has been performed here.
- **Outcome and label:** `composite_slvh_dlv = slvh OR dlv`. This is a binary structural-abnormality label, not future mortality, reduced EF, or all heart failure.
- **Prediction time T0:** the CXR examination, once age/sex and any approved pre-existing metadata are available. Echo-derived values and labels are reference outcomes, never inputs. Whether report-derived device/transplant flags were available at T0 is unresolved; the current five-feature experiment is retrospective.
- **Checklist count:** conservative main-item review below: **10/27 Met; 16/27 Not yet fully met; 1/27 Not applicable**. A main item is Met only when its applicable subitems are addressed; this is a group self-assessment, not an official certification or a score for methodological quality.

| TRIPOD+AI main item | Status | Evidence or remaining requirement |
|---|---|---|
| 1 Title | Not yet | Existing project title omits the target population and development/evaluation wording. |
| 2 Abstract | Not yet | No complete TRIPOD+AI structured abstract. |
| 3 Background and intended use | Met | Opening paragraph, A3, B5 and C2 identify the diagnostic setting, users and bias concerns. |
| 4 Objectives | Met | C2 states the modality-comparison question and diagnostic outcome. |
| 5 Data sources and dates | Met | CheXchoNet 1.0.0, source cohort and collection dates in the original dataset/paper; our local data/Colab evidence distinction is explicit in B1/C1. |
| 6 Participants and treatment context | Not yet | Full treatment context and eligibility implications are not documented for this implementation. |
| 7 Data preparation and subgroup quality checks | Not yet | Preprocessing/audit exist; demographic consistency checks are incomplete. |
| 8 Outcome assessment | Not yet | Composite specified; assessor/blinding and timing implications not fully documented. |
| 9 Predictor measurement | Not yet | Five inputs specified; T0 availability of report-derived flags not verified. |
| 10 Sample-size justification | Not yet | No formal development or evaluation precision/sample-size justification. |
| 11 Missing data | Met | Age/sex eligibility rules, median-imputation Pipeline and zero observed missing source fields documented in code/audit. |
| 12 Analytical methods | Not yet | Code describes fitting, weighting and splitting; complete calibration, clustered uncertainty and independent fusion tuning remain absent. |
| 13 Class imbalance | Met | Balanced ML weights and training-only image `pos_weight` documented; no probability recalibration has been established. |
| 14 Fairness methods | Not yet | No completed subgroup performance or fairness intervention analysis. |
| 15 Model output and thresholds | Met | Two branch scores, fusion score and validation-F2 threshold rule stated in B1/code. |
| 16 Training versus evaluation | Met | Same source/eligibility/preprocessing with patient-disjoint splits; exact Colab cohort binding limitation declared in B1. |
| 17 Ethical approval | Not yet | Dataset terms identified; no independent claim of local approval/waiver without documentary evidence. |
| 18 Open science | Not yet | Code/data-access instructions exist; historical environment, trained weights, protocol/registration and funding/conflict statements incomplete. |
| 19 Patient/public involvement | Not yet | No documented involvement statement confirmed by the team. |
| 20 Participant flow/descriptive results | Not yet | Overall audit exists; executed test flow and demographic comparisons not verified. |
| 21 Per-analysis sample sizes/events | Not yet | Local train/validation counts known; Colab test cohort not bound to the export. |
| 22 Full model specification for reuse | Not yet | Source available; exact evaluated checkpoints/weights and runtime not recovered. |
| 23 Model performance and uncertainty | Not yet | Aggregate metrics supplied; CIs, calibration and subgroup estimates incomplete. |
| 24 Updating an existing evaluated model | Not applicable | No transported model was recalibrated/updated and evaluated in this snapshot. |
| 25 Interpretation | Met | B2–B3 interpret the gain, trade-offs and non-equivalent comparisons. |
| 26 Limitations | Met | B5/C3 document selection, leakage/timing, repeated-image weighting and uncertainty. |
| 27 Usability and next steps | Met | C2/B4 restrict use to research evaluation; missing or unverified inputs require review, with proposed clinical-user and external-validation work. |

Item numbering follows [Collins et al., Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC11019967/). The self-assessment is recorded in this file so that the count can be checked directly.

### C3. PROBAST+AI — self-appraisal of our project

| Domain | Risk of bias | Evidence in the repo (file, line) | What we will do to reduce the risk |
|---|---|---|---|
| Participants and data sources | High for population-wide applicability | `results/data_audit.json` reports an existing selected dataset; `README.md:70–86` identifies the paired CXR/echo source. No external site evaluated. | Define the intended care setting; document exclusions and referral selection; obtain a matched external/temporal cohort. |
| Predictors | Unclear | `src/chexchonet_pipeline_ml_support_dl.py:17–43,93–106` restricts features; notebook JSON lines 214–242 specifies them. Device/transplant availability at T0 is not demonstrated. | Verify timestamp/provenance; use only information available at T0; compare an age/sex-only branch. |
| Outcome | Unclear | `results/data_audit.json` has zero composite consistency errors; leakage columns exclude echo values. These checks do not validate clinical label accuracy or temporal correspondence. | Audit outcome construction separately; analyse shorter pairing windows and clinician-reviewed samples privately. |
| Analysis | High | `src/chexchonet_pipeline_ml_support_dl.py:182–219` splits patients; notebook lines 740–745 fits fusion and selects its threshold on the same validation rows. `test_metrics.csv` lacks per-patient uncertainty/calibration. | Use patient-level out-of-fold fusion, separate threshold/calibration tuning, clustered bootstrap and a frozen independent evaluation. |

Applicability: adults resembling the selected PA CXR/echo cohort. Results cannot be extended to children, portable AP imaging, unselected community screening or Vietnamese care without validation. Repeated CXRs give frequently imaged patients more influence on image-level scores. The 71,589-image total must not be treated as 71,589 independent patients.

### C4. Quick checklist (Appendix §7)

| Item | Met / Not yet | Evidence |
|---|---|---|
| Datasheet | Not yet | C1 is a partial dataset description; a complete standalone datasheet remains pending. |
| Data version + checksum | Not yet fully | Version and manifest hash recorded; exact download date and archive/train-only checksums missing. |
| No identifiers; basis for data use | Not yet fully | Public package excludes row-level records; each user's access/DUA evidence still needs private confirmation. |
| Correct reporting guideline + completed checklist | Met for this self-assessment | C2 selects TRIPOD+AI and accounts for all 27 main items; 10 are Met, not full adherence. |
| Outcome, label, T0 defined | Met as a definition | C2 defines these; predictor availability at T0 remains an unresolved risk rather than proven readiness. |
| Patient-level split; preprocessing fit on train only | Met for branch development | Split/feature tests and notebook Pipelines; fusion intentionally fits on validation, with reuse limitations in B2/C3. |
| Logistic regression baseline (or suitable reason) | Met | `validation_metrics.csv`, Logistic Regression row; B1 explicitly labels it validation-only. |
| AUC + calibration curve/in-the-large/slope + Brier, with 95% CI | Not yet | Only AUROC/AP and threshold-based aggregate scores currently available; a plotted calibration cell is not evidence of a verified calibration result. |
| Is sample size sufficient; applicability limits | Not yet fully | Independent patient counts and limitations documented; formal adequacy/precision analysis and external validation absent. |

## D. AI use declaration

| Tool | Used for which part | How output was verified |
|---|---|---|
| OpenAI Codex / ChatGPT | Code assistance, source discovery, English drafting, evidence mapping and this test file | DOI/title records checked against PubMed/publisher/arXiv records; numerical claims linked to original locations or repository CSV/JSON; arithmetic checked by `src/verify_exam2.py`. Members must review the papers and be able to explain the answers orally. |
| AI-assisted review of the existing pipeline | Identification of validation reuse, missing cohort provenance and unverified calibration/uncertainty | Checked against actual notebook code and existing export receipts. No model was retrained, no measured score fabricated, and no missing checkpoint, access approval or individual contribution was invented for this test. |

The numerical evidence remains the existing run. Additional analyses and future dates are plans. Automated source checks do not establish that each member has personally read every paper; all three members remain responsible for reviewing the final submission.
