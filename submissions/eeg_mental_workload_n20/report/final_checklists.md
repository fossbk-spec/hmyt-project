# Final self-assessment · N20

## FAIR

| Principle | Available evidence | Remaining limit |
|---|---|---|
| Findable | [STEW DOI](https://doi.org/10.21227/44r8-ya50) and [datasheet](datasheet_stew.md) | No separate DOI for derived features. |
| Accessible | IEEE DataPort provides the public dataset. The [instructions](../README.md#reproduce) describe regeneration. | Private EDF headers can identify the participant. Raw EDF files are excluded. |
| Interoperable | CSV with subject, label and EEG variables. Channel names and bands are described in the project. | No formal machine-readable data dictionary or confirmed BIDS conversion. |
| Reusable | [Source](../src/), package versions and [feature hash](evidence/run.txt) support reproducibility. KT2 C1 records CC BY 4.0 for STEW. | The raw ZIP checksum was not recorded. Do not assume the same license for other data. |

## TRIPOD+AI

The [final report](N20_final_report.docx), Appendix A, records 32 Met, 10 Partly, 4 Not yet and 6 NA. The [earlier checklist](tripod_ai_checklist.md) describes KT2. These counts measure reporting coverage.

| Item | Topic | Status | Where in this report / note |
| --- | --- | --- | --- |
| 1 | Title | Met | Title names development and internal validation, population (STEW) and outcome |
| 2 | Abstract | Met | Abstract |
| 3a | Background | Met | Sec. I–II |
| 3b | Target population and purpose | Partly | Purpose (workload warning) in Sec. I; intended users not described |
| 3c | Health inequalities | Partly | Male-only sample and missing age noted (Sec. III-A, Limitation 5); not analysed |
| 4 | Objectives | Met | Sec. I (development and internal validation) |
| 5a | Data sources | Met | Sec. III-A (STEW, DOI, licence) |
| 5b | Data dates | Partly | Download date given; collection dates not reported by [12] |
| 6a | Study setting | Met | Laboratory, single centre, Emotiv EPOC (Sec. III-A) |
| 6b | Eligibility criteria | Met | Sec. III-A, from the full text of [12] |
| 6c | Treatments | NA | Healthy volunteers, no treatment |
| 7 | Data preparation | Met | Sec. III-C, Fig. 1 |
| 8a | Outcome definition | Met | Sec. III-B |
| 8b | Outcome assessors | NA | Outcome is the experimental condition |
| 8c | Outcome blinding | NA | Condition fixed by protocol |
| 9a | Initial predictors | Met | Bands chosen a priori from [2] (Sec. III-D) |
| 9b | Predictor definitions | Met | Sec. III-D; src/stew_pipeline.py |
| 9c | Predictor assessors | NA | Computed automatically |
| 10 | Sample size | Partly | n reported; no formal calculation (Limitation 3) |
| 11 | Missing data | Met | No NaN; 906 epochs rejected (Sec. III-A, III-C) |
| 12a | Data use and partitioning | Met | GroupKFold by subject (Sec. III-F) |
| 12b | Predictor handling | Met | log10, relative power, scaler in pipeline (Sec. III-D, III-E) |
| 12c | Model type and building | Met | Sec. III-E |
| 12d | Cluster heterogeneity | Partly | Fold SD reported; per-subject results not reported |
| 12e | Performance measures | Met | Sec. III-F, Table I |
| 12f | Model updating | Not yet | No recalibration (Sec. V, Calibration) |
| 12g | Prediction calculation | Met | Code in src/ |
| 13 | Class imbalance | Met | Near-balanced; no resampling (Sec. IV-A) |
| 14 | Fairness | Not yet | Subgroups could not be analysed (Limitation 5) |
| 15 | Model output | Met | Probability of High, threshold 0.5 (Sec. III-E) |
| 16 | Development vs evaluation | NA | Internal validation only |
| 17 | Ethical approval | Met | Ethics Statement; original approval [12] |
| 18a | Funding | Met | None (student project) |
| 18b | Conflicts of interest | Met | None |
| 18c | Protocol | Met | No separate protocol |
| 18d | Registration | Met | Not registered |
| 18e | Data sharing | Met | Data and Code Availability |
| 18f | Code sharing | Met | Data and Code Availability |
| 19 | Patient and public involvement | Met | None |
| 20a | Participant flow | Partly | Epoch flow 7,104 → 6,198 (Sec. III-C, Fig. 1); no flow diagram |
| 20b | Participant characteristics | Partly | Male graduate students; age not reported [12] |
| 20c | Evaluation data comparison | NA | No separate evaluation dataset |
| 21 | Participants and events | Met | 48 subjects; 3,205 Low / 2,993 High epochs |
| 22 | Full model specification | Partly | Code available; coefficients not exported |
| 23a | Performance estimates | Met | Table I, Fig. 3 |
| 23b | Cluster performance heterogeneity | Partly | Fold SD only |
| 24 | Model updating results | Not yet | — |
| 25 | Interpretation | Met | Sec. V |
| 26 | Limitations | Met | Sec. V, Limitations |
| 27a | Poor-quality input data | Partly | Artefact rule described; deployment guidance not written |
| 27b | User interaction and expertise | Not yet | — |
| 27c | Next steps | Met | Sec. VI |

## PROBAST+AI

Project-level summary adapted from [KT3 E2](bai_kiem_tra/kiem_tra_lan_3.md). This is a self-assessment.

| Domain | Risk of bias and applicability |
|---|---|
| Participants | Low for the narrow STEW comparison. Applicability concern is high because the sample is male and from one institution. |
| Predictors | Unclear. Eye and movement artifacts may contribute to classification. |
| Outcome | Low for distinguishing the assigned STEW tasks. Unclear for the pilot because task timing remains unconfirmed. |
| Analysis | High. There are only 48 independent STEW participants, calibration slope is 0.5637 and LOSO reuses the same cohort. |

Overall risk is high. Future validation should use independent participants and synchronized task logs.

[FAIR](https://doi.org/10.1038/sdata.2016.18) · [TRIPOD+AI](https://doi.org/10.1136/bmj-2023-078378) · [PROBAST+AI](https://doi.org/10.1136/bmj-2024-082505)
