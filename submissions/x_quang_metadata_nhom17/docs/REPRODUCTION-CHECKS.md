# Completed archive, DUA and original-score checks

This follow-up addresses items 1–3 requested after the instructor's reproducibility review. **No fresh training/GPU run was started**; the user explicitly requested that item 4 not proceed. Installing an isolated Python interpreter for preparation did not train or run an image model.

## 1. Valid archive and embedded file checksums

The local CheXchoNet v1.0.0 ZIP is **2,905,808,151 bytes**, containing **71,589 image entries**. Its SHA-256 is:

```text
07a81e1c844614869b13d67bd1f4c6b7b49cf01ea0687d2682d7026f22dacf20
```

ZIP CRC validation passed. All **71,591** files listed in its embedded `SHA256SUMS.txt` matched; zero missing or mismatched files. Embedded manifest SHA-256: `4071b94ce0bea78284188d1b9d914d0a1cd2ccb5ffe1dcf5addfd3a1f1ef4bfa`.

The enclosed metadata checksum is `656af761d7d21924d3a52e18e8fcd58fc98e3dea6b290f90ea11a87097b97184`, matching the frozen training plan. This verifies the supplied archive against its embedded manifest; it is not a newly authenticated download, nor proof of an unrecorded training-time archive hash. The previous 4.47 MB invalid ZIP hash is historical, not the dataset checksum.

Aggregate receipts: `results/reproducibility/archive_audit.json`, `embedded_hash_audit.json`; updated record: `docs/data_access/checksums_current.json`. No file-level patient/examination names or source images are included in these receipts.

## 2. Existing signed DUA verified privately

The authenticated PhysioNet account's Agreements page listed an existing **PhysioNet Restricted Health Data Use Agreement 1.5.0 for CheXchoNet v1.0.0**, signed **5 October 2026**. The project-specific signed-agreement page was also viewed. No new agreement was accepted or signed by the agent.

The personal account name, agreement record number and account-specific URL are retained in the local private verification note; they are not committed or distributed in this public package. This is evidence of the existing agreement, not a change to its terms or permission to redistribute patient data.

## 3. AUC/AP recalculated from original saved scores

The original retained-score CSV, candidate paired-threshold CSV and frozen private role manifest were obtained through authorized Drive access and processed locally. No patient rows or identifiers are published. Checks established exact one-to-one examination coverage and matching labels; retained probabilities match the candidate artifact's original-probability column within 1e-12. The canonical patient-role digest matches the frozen plan, with no patient assigned to multiple roles.

Evaluation cohort: **2,212 images, 741 patients, 285 positive images**, reused threshold development. Fixed thresholds are from the existing research decision; no retuning occurred.

| Model | Recalculated ROC-AUC | Recalculated AP | TP / FN / FP / TN |
|---|---:|---:|---|
| Retained fusion | 0.7711942024235473 | 0.40032164306586443 | 199 / 86 / 571 / 1356 |
| CheXpert candidate | 0.7702728539043509 | 0.4034298314980814 | 198 / 87 / 595 / 1332 |

All recomputed listed metrics match the saved research-decision values within 1e-12. Receipt: `results/reproducibility/recomputed_auc_ap.json`, including source file SHA-256 hashes.

To repeat this CPU-only check, use Python 3.12.14 and `requirements-score-audit.txt`. Obtain the three CSVs through authorized access; keep them outside the public source tree:

```sh
python -m pip install -r submissions/x_quang_metadata_nhom17/requirements-score-audit.txt
python submissions/x_quang_metadata_nhom17/src/audit_saved_scores.py --retained-scores /private/retained_scores.csv --candidate-scores /private/candidate_scores.csv --manifest /private/manifest.csv --output score-audit.json
```

Expected: `status: PASSED`, `images: 2212`, `patients: 741`, both model entries `all_reported_metrics_match: true`. Output contains aggregate values/hashes only. This script does not download data, read image files, fit models or use CUDA.

## Evidence limit

These checks establish archive integrity, an existing signed agreement, and reproducibility of evaluation from the original saved predictions. They **do not** establish freshly regenerated predictions, retraining reproducibility, independent/external validation or clinical approval. The original public arithmetic/fixture smoke remains a separate evidence level. Fresh training is explicitly **not performed at the user's request**.

AI disclosure: Codex assisted with local checksum/score computation and documentation. No new training, reviewer, agreement or validation result is invented.
