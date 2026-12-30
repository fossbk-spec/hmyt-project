# REFUGE 2018 dataset datasheet — N12 M4

## Motivation and provenance
Source: REFUGE Challenge, [organizer](https://refuge.grand-challenge.org/REFUGE2018/), [terms](https://refuge.grand-challenge.org/Rules/), [publication](https://doi.org/10.1016/j.media.2019.101570). The dataset was built to benchmark glaucoma assessment in colour fundus photographs. N12 uses the released image-level glaucoma labels for binary classification. The reference OD/OC masks are a separate descriptive vCDR analysis, not classifier inputs. No clinical diagnosis is claimed.

## Composition and collection
| Original partition | Device | Count | Positive labels used |
|---|---|---:|---:|
| Train | Zeiss | 400 | 40 |
| Validation | Canon | 400 | 40 |
| Challenge test | Canon | 400 | Not available in N12 evaluation |

The labelled development set has 720 negative and 80 positive images. The analysis unit is the image; the number of independent patients or eyes and demographic strata are not established from the archive. Do not infer absence of repeated patients from unique image identifiers. Acquisition hardware/domain shift is reported by original partition; no independent external validation of the hybrid.

## Preprocessing and labeling
The historical notebook receives precomputed RGB crops from Images_Cropped and matching index.json; upstream crop implementation is not authenticated. Resize bicubic to 384×384; LAB CLAHE (clip 2, grid 8×8) when OpenCV available; ImageNet normalization. Image-wise transformations do not fit distribution parameters across the dataset. Data augmentation and weighted sampler run only in training folds; validation transforms are deterministic. Image-level StratifiedKFold(5, shuffle=True, random_state=42) jointly stratifies source and label. In each fold 640 development images (64 positive) train and 160 (16 positive) validate; reconstructed archived image identifier overlap is zero and each image is held out exactly once. **This is an identifier audit, not patient/eye-level or pixel duplicate validation.** Source selection/crop provenance remains a risk. The historical notebook loaded challenge test crops for inference and diagnostics; no labelled test metrics or test-based threshold tuning are claimed. The new OOF audit reads development scores only.

## Uses and limitations
Coursework and research comparison only. Not a clinically validated diagnostic, screening triage device, automatic OD/OC segmenter, or automatic clinical vCDR estimator. Threshold selected on pooled OOF is descriptive and requires independent prospective validation. No automatic patient-level independence, demographic fairness or external transportability claim. No independent clinical calibration.

## Distribution and reproduction
Access data directly from the organizer, accepting applicable terms. Do not redistribute images, masks, row-level predictions, patient identifiers, or trained weights via this public repo. For a locally authorized cropped development package, use `python src/verify_authorized_data.py --root /path/to/authorized/REFUGE --out /private/new-audit.json` to check expected counts, filenames and exact encoded file-hash overlaps, without opening test. It does not reconstruct the missing upstream crop pipeline. Input archive checksum is not known; this tool computes local integrity hashes, not a claim of matching original image bytes. Historical score-only replay and model reconstruction limitations are documented in the README. The OOF aggregate can be verified directly from the authorized artifact SHA-256 in the new audit JSON.

## Maintenance
Version: REFUGE Challenge 2018. Historic M4 PR #36; N12 coursework. Original data source and terms remain controlled by organizer. Future work: patient-aware metadata, validated crop pipeline, locked external evaluation and OD/OC segmentation with vCDR error.
