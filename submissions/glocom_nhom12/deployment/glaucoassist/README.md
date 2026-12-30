# GlaucoAssist AI 3.0 — Research demo

A self-contained, offline fundus-image review demonstration for academic presentation. The HTML contains the interface, JavaScript, styles and a synthetic demonstration image. It does not require Python, GPU, an account or an internet connection.

## Run

1. Open [GlaucoAssist_FINAL.html](GlaucoAssist_FINAL.html) on GitHub and select **Download raw file** (or clone the repository).
2. Open the downloaded HTML with Chrome or Microsoft Edge. GitHub's file preview is not the running web app.
3. Choose the included synthetic example, or use an authorized image locally. Review image quality, check the original image and optionally mark the optic disc/cup landmarks to calculate vCDR. Confirm the measurement before exporting a report.
4. Use local records and encrypted archive/export only on an authorized device. Do not upload clinical images or record archives to GitHub.

## Features and limitations

- Technical image-quality traffic light, viewing enhancements and zoom; thresholds are not validated clinical acceptance criteria.
- Semi-automatic RGB contour proposal, four-point manual vCDR measurement, and optional user-supplied reference masks. All proposed contours require review; there is no validated automatic OD/OC segmentation.
- Local case comparison, follow-up chart, password-encrypted archive and A4 printing/PDF.
- Hybrid F0 inference and Grad-CAM are disabled by design: CPU/CUDA parity has not passed the required tolerance. This is **not a diagnostic tool**, nor a clinically validated device.
- The displayed historical F0 OOF metrics refer to the subsequent REFUGE V10 full-fundus statistical study, not website performance or an independent test. HMYT N12's original M4 crop-model study is distinct; its metrics remain unchanged. No training or test access was performed for this deployment.
- No model checkpoints, private per-image records, raw REFUGE images, or clinical identifiers are included.

## Reproducibility / technical verification

- [Archived Windows acceptance report](docs/FINAL_Test_Report.md) identifies tested, blocked and untested functions. The HTML is an unchanged, previously tested build.
- SHA-256: `f155bf87795263863257bfa44074590a7432ad6913ff4b1d895af366c918afed`
- File size: 2,868,035 bytes. The verified HTML is the complete runnable browser source; no stale build-source copy is included.
- This repository addition is an educational demonstration supplement, not a replacement for the scientific report or a request for clinical approval.
