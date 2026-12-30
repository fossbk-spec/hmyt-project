# N17 reproducibility follow-up

Addresses the instructor's technical review dated 29 December 2026. This is not a grade or an assertion of a fresh training run.

## Snapshot identity

Repository: https://github.com/pthaianh2006-rgb/hmyt-project; directory: `submissions/x_quang_metadata_nhom17/`; Final PR: https://github.com/fossbk-spec/hmyt-project/pull/52.

| Scope | Confirmed snapshot |
|---|---|
| Final reviewed by instructor | `afac41b153e6cec44be5eab389ee611d7ee0c889` |
| KT3 confirmation in issue #50 | `afac41b153e6cec44be5eab389ee611d7ee0c889` |

The identifiers happen to be equal. Final covers the whole group submission; KT3 covers `report/bai_kiem_tra/`. Do not infer one from the other in future revisions. The corresponding public report is `report/Current-20261211.md`. Confirmation: https://github.com/fossbk-spec/hmyt-project/issues/50#issuecomment-8143466979. This follow-up extends that snapshot without replacing the historical evidence; see `reproducibility_versions.json`.

## One public command with expected output

From the repository root, use **Python 3.12.14, CPU**; standard library only (`requirements-reproduction.txt`). No pip packages, CUDA, patient data, credentials or network access are needed:

```sh
python submissions/x_quang_metadata_nhom17/src/reproducibility_smoke.py --output-dir verification-n17
```

Keep the writable output directory outside the submission source folder. The command writes `aggregate.json`, `aggregate.log`, `normal.log`, `optimized.log` and `smoke.json`. Tests generate temporary synthetic fixtures under that output directory. Expected fields:

```json
{
  "status": "PASSED",
  "scope": "saved-count arithmetic and synthetic fixtures only",
  "trained_model_inference": false,
  "retraining": false,
  "auc_recomputed": false,
  "independent_validation": false,
  "tests_per_mode": 13,
  "retained_fnr": 0.3017543859649123,
  "retained_fpr": 0.2963155163466528,
  "candidate_fnr": 0.30526315789473685,
  "candidate_fpr": 0.30877010897768553
}
```

All three exit codes must be zero. Platform and Python fields describe the actual runtime. Aggregate run ID/time are intentionally variable. Tests check corruption, source-file identity and synthetic manifest keys/roles/patient overlap in both normal and optimized Python. Execution receipts: `results/reproducibility/`.

## Interpret the saved matrices correctly

Source: `results/completed_20261211/chexpert_multitask/public/research_decision.json`.

| Configuration | TP / FN / FP / TN | FNR | FPR | Saved AUC, not recomputed here |
|---|---|---|---|---|
| Retained original_locked | 199 / 86 / 571 / 1356 | 30.1754% | 29.6316% | 0.7711942 |
| Latest CheXpert candidate | 198 / 87 / 595 / 1332 | 30.5263% | 30.8770% | 0.7702728 |

FNR = FN/(TP+FN); FPR = FP/(FP+TN). The instructor's 30.53%/30.88% correctly refer to the candidate, not the retained model. Each row covers 2,212 images (285 positive, 1,927 negative) from 741 threshold-development patients. These are per-image outcomes. Neither model meets both error rates below 20%.

A confusion matrix at one threshold cannot recover ROC-AUC/AP. Original scores and labels are needed. Saved scalar AUC/AP remain unverified by this public check. Reused threshold development and the previously viewed historical test are not independent or external validation. November metadata baselines must not be mixed with December image/fusion results.

## Observed training environment and data access

The recorded environment in `results/completed_20261211/retrain90/public/frozen_training_plan.json` is Python 3.13.18, Linux x86_64/glibc 2.39; numpy 2.4.6, pandas 2.2.3, scipy 1.16.3, scikit-learn 1.6.1, joblib 1.6.0, torch 2.14.1+cu130, torchvision 0.29.1+cu130 and Pillow 13.0.0. `requirements-colab-target.txt` now mirrors that receipt rather than a hypothetical environment. CUDA was used; exact GPU model is not recorded there. Training also imports tqdm, whose historical version was not recorded. Reinstallation of this partial historical lock and a clean GPU rerun remain unverified.

Obtain authorized **CheXchoNet v1.0.0** from https://physionet.org/content/chexchonet/1.0.0/ under its Restricted Health Data License/DUA 1.5.0. Keep `metadata.csv` and `images/` in a private directory, pass it via notebook `DATA_ROOT`/`PROJECT`, and use a fresh run directory. Never upload these inputs to the public repository.

Verify frozen metadata SHA-256 `656af761d7d21924d3a52e18e8fcd58fc98e3dea6b290f90ea11a87097b97184` and canonical LF patient-role digest `1e9ec1209af40c8e3582f1eb3a3cdfa36a24fa64b0c1fcce2f34da9f5b13c425` before training. Regenerating a manifest is not a checksum match. These hashes do not authenticate every image byte. Subsequent follow-up verified the valid 2,905,808,151-byte archive (SHA-256 `07a81e1c844614869b13d67bd1f4c6b7b49cf01ea0687d2682d7026f22dacf20`), CRC and all 71,591 embedded hashes. The previous invalid 4.47 MB file is retained only as a historical audit entry. The existing project-specific DUA signed 5 October 2026 was verified privately; the personal record ID is not public. See `docs/data_access/checksums_current.json` and `REPRODUCTION-CHECKS.md`.

Frozen roles (images/patients): train 50233/17282; branch validation 2548/925; fusion fitting 3956/1296; calibration 2254/741; threshold development 2212/741; historical test 10386/3704. Roles are patient-disjoint. DenseNet seed 42; EfficientNet seed 43. Fusion uses grouped 3-fold CV on fusion-fit; sigmoid calibration uses calibration patients; the operating threshold uses threshold-development patients. Echo measurements are labels or train-only auxiliary targets, not inference predictors. Exact configuration/source digests are in the frozen plan.

## What was and was not executed

Public arithmetic and synthetic regression checks were executed, with logs. During web deployment, frozen-checkpoint inference on a synthetic image was checked separately; that establishes software execution, not dataset-level AUC or clinical performance. Recomputing AUC/AP on private scores and retraining on source images were **not performed** in this follow-up.

An initial desktop sandbox attempt failed because temporary files were denied permission. The wrapper now gives subprocesses a writable temporary directory. The execution note records this failure rather than counting it as successful. No independent human review, new CI, independent validation or clinical approval is claimed. Logs contain no patient data.

Teaching/publication reuse requires source/license checks, deidentification, agreement on reuse and instructor approval. Technical checks do not grant those permissions. Codex assisted with code, documentation and technical execution; no new model training or independent clinical validation is claimed.

### Later original-score audit

The statement that the public smoke does not recompute AUC/AP remains correct. A separate local audit of authorized original per-examination score files has now recomputed AUC/AP and matched both models; only aggregate receipts are public. See `REPRODUCTION-CHECKS.md`. Fresh GPU training was not started at the user’s request.
