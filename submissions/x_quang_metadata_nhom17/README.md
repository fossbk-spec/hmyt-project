# CheXchoNet cardiac structure screening final submission

Group N17 (`group_code: nhom17`) · ET4248, class 176060 · submitted 28 December 2026.

Members: 202414821, 202414865, 202414845. Group-declared contribution shares are 60%, 20%, 20%, respectively. These are declared shares, not inferred from Git authorship. The project studies screening for the composite of echo-defined severe left ventricular hypertrophy (SLVH) or dilated left ventricle (DLV) using paired chest X-rays and metadata available at prediction time.

## Current final evidence

Completed Colab runs trained DenseNet-121 and EfficientNet-B0 image experts and an age/sex metadata branch, followed by grouped out-of-fold logistic fusion, separate calibration and threshold development. Subsequent CheXpert direct and auxiliary-supervision experiments completed six epochs each. Their candidate did not pass the prespecified improvement gate; `original_locked` was retained. The November statement that V2 image training had not run is historical and does not describe this final submission.

All headline results below use the same **2,212 threshold-development images from 741 patients**, including 285 positive images. This development set has been viewed repeatedly; it is **not independent or external validation**.

| Model | ROC-AUC | Average precision | TP | FN | FP | TN | FNR | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Retained fusion | 0.7712 | 0.4003 | 199 | 86 | 571 | 1356 | 30.18% | 29.63% |
| Latest CheXpert candidate | 0.7703 | 0.4034 | 198 | 87 | 595 | 1332 | 30.53% | 30.88% |

The retained model has sensitivity 69.82%, specificity 70.37% and count-derived F2 0.520942. Neither model meets the simultaneous target FNR <20% and FPR <20%. These are per-image counts, not per-patient classifications. Source: [research decision and exact metrics](results/completed_20261211/chexpert_multitask/public/research_decision.json).

## Where to read the final materials

| Material | Current location |
|---|---|
| Current manuscript text and limitations | [December results report](report/Current-20261211.md) |
| Final Word/PDF report, PPTX/PDF slides, poster and standalone FAIR/TRIPOD+AI/PROBAST+AI appendix | [N17 group Drive](https://drive.google.com/drive/folders/1UcPChBfzjZpNbAoaLMw4j-t-_fa7ukzW) |
| Three examination source files and index | [Progress tests README](report/bai_kiem_tra/README.md) |
| Final KT3 answer | [kiem_tra_lan_3.md](report/bai_kiem_tra/kiem_tra_lan_3.md) |
| Training, fusion and evaluation receipts | [Completed December aggregate evidence](results/completed_20261211/) |
| Data dictionary and T0 restrictions | [Data dictionary](docs/data_dictionary.md) |
| Access, version and exact metadata checksum | [Dataset access](docs/data_access/) |
| Technical review and actual regression checks | [Review note](docs/technical_review.md), [test receipt](results/kt3/technical_review_receipt.json) |
| Original reporting checklist map | [52-row TRIPOD+AI evidence map](report/HW12-15/N17-CheXchoNet-TRIPOD-AI-Evidence-Map.csv) |
| Final project PR | [Upstream PR #52](https://github.com/fossbk-spec/hmyt-project/pull/52) |
| KT3 confirmation and final SHA | [Existing issue #50 comment](https://github.com/fossbk-spec/hmyt-project/issues/50#issuecomment-8143466979) |

The week-7 and HW12-15 files are retained as dated historical artifacts. They must not override the completed December results above. Reference-paper PDFs and restricted clinical rows are not redistributed in the public repository; use the bibliography and authorized source links.

## Cohort and patient separation

CheXchoNet v1.0.0 contains 71,589 images from 24,689 patients and 9,861 composite-positive images. Each patient belongs to exactly one role.

| Role | Images | Patients |
|---|---:|---:|
| Train | 50233 | 17282 |
| Branch validation | 2548 | 925 |
| Fusion fitting | 3956 | 1296 |
| Calibration | 2254 | 741 |
| Threshold development | 2212 | 741 |
| Historical test | 10386 | 3704 |

Source: [split summary](results/completed_20261211/retrain90/public/split_summary.json). Images and metadata are paired by patient and examination keys. Echo measurements define outcomes or train-only auxiliary targets; they are not inference predictors. The separate week-12 age-only LR audit (AP 0.1462, AUROC 0.5220) remains historical metadata evidence and is not a substitute for the retained image/metadata fusion result.

## Reproduce the checks

Instructor follow-up: [snapshot identity, observed environment, expected output and evidence limits](docs/REPRODUCIBILITY.md); [separate Final/KT3 version map](docs/reproducibility_versions.json). Both confirmed historical snapshots currently equal `afac41b153e6cec44be5eab389ee611d7ee0c889` but have different scopes.

Quick public check, Python **3.12.14**, CPU, standard library only:

```sh
python submissions/x_quang_metadata_nhom17/src/reproducibility_smoke.py --output-dir verification-n17
```

Expected: `PASSED`, 13 synthetic tests in each of normal/optimized modes; retained FNR/FPR 30.1754%/29.6316%, candidate 30.5263%/30.8770%. ROC-AUC/AP are **not recomputed** from a confusion matrix. [Execution logs and receipts](results/reproducibility/) identify the exact checked snapshot and runtime.

From the repository root, Python's standard library is sufficient for the aggregate and file-identity checker and the synthetic KT3 regression tests:

```sh
python submissions/x_quang_metadata_nhom17/src/verify_kt3_aggregate.py --receipt verification.json
python -m unittest discover -s submissions/x_quang_metadata_nhom17/tests -p 'test_kt3_*.py'
```

These checks verify aggregate arithmetic, KT1/KT2 identity and synthetic corruption cases; they do not retrain a model or establish independent performance. The 13 regression test methods passed in normal and optimized Python for the technical code revision; see the receipt for scope.

Full image-training reproduction requires authorized [PhysioNet CheXchoNet access](https://physionet.org/content/chexchonet/1.0.0/), a private data directory and GPU resources. The completed-run notebooks are [Retrain90](src/completed_20261211/N17-CheXchoNet-Retrain90-RunAll.ipynb) and [CheXpert direct/auxiliary experiments](src/completed_20261211/N17-CheXchoNet-CheXpert-Multitask-SourceFix-RunAll.ipynb). Use their documented environments; a clean end-to-end GPU rerun is not claimed here.

## Remaining limitations and disclosure

- Reused development and historical-test observations do not establish external generalization or clinical utility.
- Latest fusion ROC-AUC/AP and calibration slope/intercept patient-clustered confidence intervals, formal Riley sample-size calculations, complete image XAI and subgroup evaluation remain incomplete.
- The metadata-only bootstrap confidence interval belongs to that metadata model and cannot be attached to the fusion ROC-AUC 0.7712.
- Independent human PR review is not complete. AI-assisted technical checking and contribution percentages do not satisfy the separate KT3 requirement for a reviewer different from the author.
- The existing project-specific PhysioNet DUA was verified privately (signed 5 October 2026); its personal record ID is not published. A valid 2,905,808,151-byte archive and its embedded checksums were verified; see [checksum scope](docs/data_access/checksums_current.json). No new GPU training was started, at the user’s explicit request.

Code, evidence synthesis and documentation received Codex assistance, disclosed in [AI log](docs/ai_disclosure_log.md) and KT3 Part F. No model training, independent reviewer, confidence interval or approval is invented. The original `topic_id` is preserved pending the instructor's official identification of the self-proposed topic.

## Completed checksum, DUA and original-score follow-up

[Updated evidence](docs/REPRODUCTION-CHECKS.md): a valid archive containing 71,589 images passed CRC and all 71,591 embedded file hashes. Existing DUA verified privately. AUC/AP recalculated from original saved scores match both final retained and candidate reports. This is saved-score reanalysis, not new inference, training or independent validation. Fresh training was explicitly cancelled before starting.
