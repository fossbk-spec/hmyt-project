# Crop-context comparison: 0% vs 15%

**Status:** preprocessing exports and QC are complete; model comparison was stopped before training.

## Summary

The two requested crop-0% preprocessing branches were exported without changing the existing crop-15% baselines:

- `histogram_0pct`: full-frame foreground-mask histogram equalization.
- `nyul_0pct`: the existing frozen ThyroidXL-train Nyul reference.

The crop is the exact half-open canonical bounding box, with no added margin. Both branches retain aspect-preserving bilinear resize to 224 × 224, symmetric black padding, and ImageNet normalization. Full-frame grayscale conversion, mask creation, and intensity transform precede the crop. No augmentation was applied during export.

Each branch contains 11,635 ThyroidXL and 5,000 TN5000 tensors (float32, NCHW, 224 × 224), manifests, per-image QC metrics, split summaries, 12 QC contact sheets, configuration, and checksums. Independent verification found:

- All 33,270 tensor rows have the expected shape, finite values, and the canonical manifest order.
- Exported labels, sample IDs, image hashes, splits, and boxes match the canonical and baseline manifests. Crop geometry fields equal the exact bounding box.
- All 21 listed file checksums in each branch (42 total) match.
- For each of the 12 preflight samples, both 15%-baseline tensors reproduced exactly; the corresponding 0% crop bounds matched the canonical box.

No model was trained, no checkpoint or threshold was selected, and no model metrics or test inference were run. The QC-only inspection of test images below was not used to select a method or crop.

## Visual QC

Reviewed all 12 paired preflight cards in `preflight/` and four additional cards for per-image metric extremes. These are image-level visual observations, not clinical adjudication.

| Dataset / split / sample | Observation |
|---|---|
| ThyroidXL / train / `00000058_2201CE11_0` (label 0) | The broad target remains visible at 0% and 15%; 0% is tighter, while 15% retains more surrounding tissue. No clear edge truncation. Histogram output looks more locally contrasty than Nyúl in this example. |
| ThyroidXL / test / `00000126_418A6BA8_0` (label 1) | The target remains visible in both crops; 0% leaves little context. Histogram is visibly higher-contrast/sharper than Nyúl here. No unequivocal lesion truncation. |
| TN5000 / test / `000076` (label 1) | The target is visible in both crop sizes; 0% is tight but no clear truncation is apparent. This was visual QC only. |
| TN5000 / train / `000002` (label 0) | The box is small relative to the frame. Caliper/cross-like overlays remain in the crop at both margins; 15% adds surrounding tissue but does not remove the overlays. |
| TN5000 / train / `000380` (label 0) | The canonical box is only 18 pixels wide and appears to enclose a tiny marker/cross-like feature rather than an identifiable lesion in the displayed frame. The resulting crops do not show a clearly identifiable lesion. This is a material bbox/annotation concern requiring adjudication; the image alone cannot establish the intended target. |
| TN5000 / train / `001160` (label 1) | This is the lowest-mask-ratio image. The target-like echogenic structures remain visible at both crop sizes; a large acoustic-shadow/dark region and image-edge annotations remain. No clear crop-induced truncation is evident. |
| ThyroidXL / train / `00002656_2BDAE5A3_1` (label 0) | This has the largest output black-pixel ratio. The black bands are consistent with aspect-preserving resize and symmetric padding for the wide crop; the boxed region is visible in both branches. |
| TN5000 / test / `003383` (label 1) | This has the lowest histogram-output mean. The dark target region and caliper overlays are visible in both crop sizes. No clear crop-induced truncation is evident. This was visual QC only. |

Across the reviewed images, histogram often appears more contrasty than Nyúl, while Nyúl appears smoother/lower-contrast in some examples. The visual difference is consistent with the separate intensity transforms and is not evidence that one crop size is better. Some 0% crops are notably tight. The `000380` concern is not resolved by comparing 0% with 15%: both inherit the same canonical box.

## Per-image QC metric extremes

These are observed extrema, not rejection thresholds. No image was excluded based on a metric.

| Metric | Histogram 0% | Nyúl 0% |
|---|---|---|
| Lowest output mean | 17.12, TN5000 test `003383` | 22.90, ThyroidXL validation `00002927_BE4B583B_0` |
| Highest output black-pixel ratio | 0.7232, ThyroidXL train `00002656_2BDAE5A3_1` | Same sample and value |
| Lowest mask-pixel ratio | 0.3125, TN5000 train `001160` | Same sample and value |
| Lowest crop width | 18 px, TN5000 train `000380` | Same sample and value |
| Lowest within-image output standard deviation | 21.53, TN5000 train `000912` | 11.59, TN5000 test `003575` |

The split-level summary means show the expected transform-related intensity differences. Across splits, mean black-pixel ratios were approximately 0.205–0.289 for both crop sizes; the padding ratio is primarily governed by crop aspect ratio. Nyúl degenerate-fallback counts were zero in every split. Consult each branch’s `qc_summary.csv` and `qc_metrics.csv` for exact split aggregates and per-image values.

## Training stop: split integrity and ROI review

The manifest audit found **65 TN5000 exact-image-hash groups spanning partitions; 42 touch test**. TN5000 test has 1,000 rows but only 992 unique image hashes. Labels do not conflict within these groups, but duplicates across train/validation/test can leak image content and invalidate an independent evaluation. Examples include:

- `000077` and `000078` (train) and `000079` (validation) share an image hash.
- `000245` (validation) and `000246` (test) share an image hash.
- `000330` (train) and `000331` (validation) share an image hash.

The suspicious TN5000 `000380` bbox is an additional annotation-QC issue. Together, these findings meet the requested stop condition. Training the four branches on the current split would not provide a defensible comparison, so no training or model evaluation was started.

ThyroidXL also has within-partition duplicates (35 hash groups; 2,083 unique hashes among 2,094 test rows), but the audit found no cross-partition duplicate groups there. TN5000 has 119 duplicate hash groups overall and no duplicate-label conflicts.

## Recommendation and required next steps

1. Adjudicate TN5000 `000380` and other questionable ROI boxes against the source images and annotation protocol. Decide whether to correct, retain, or exclude the row, documenting the decision.
2. Resolve TN5000 split leakage by grouping exact-image hashes before assigning partitions, or by an explicitly justified deduplication policy. Recheck that no hash crosses train/validation/test and that labels, counts, and the intended unit of analysis are consistent.
3. If either annotations or split assignments change, regenerate or realign **all four** arms—histogram 0%, histogram 15%, Nyúl 0%, and Nyúl 15%—with new manifests, QC metrics/contact sheets, and checksums. Confirm tensor-to-manifest order, labels, splits, and bbox geometry before training.
4. Only then run the controlled four-branch training comparison. Select checkpoints and thresholds using validation alone; lock those choices before a single final test evaluation.

## Reproducibility and files

- New exports: `histogram_0pct/` and `nyul_0pct/`.
- Visual samples and split audit: `preflight/preflight.json` and the 12 PNG cards under `preflight/`.
- Crop export script SHA-256: `f78dc0887aa124b172f34fc3b6ce708bce072ce7c48acc57389043ef55d241bf`.
- Preprocessing script SHA-256 recorded in both configs: `a7add53faccd8e9cb30237a0d74cd191ac935635891a64c0127c817f2370a3b4`.
- Export environment: Python 3.12.10, NumPy 2.5.4, Pillow 13.0.0, SciPy 1.18.1. Seed 42 is recorded for bookkeeping; preprocessing used no random operations.
- Checksums for each export are in its `SHA256SUMS.json`.
