# AI and AI-Assisted Technologies Disclosure Log

- **Project:** `roi_loan_nhip_tim_n10` (`ptbxl-mi-localization`, Topic ID `1.2`, Group `n10`)
- **Members (MSSV):** `202414827`, `202414843`
- **Last updated:** `2026-12-29`

## 1. Statement of Responsibility
Our team uses AI assistants strictly as productivity, coding, debugging, and formatting tools. **All experimental results, CSV/JSON outputs, citations, statistical analyses, and clinical interpretations were executed and verified directly by our team.** We take **100% responsibility** for the accuracy, integrity, and originality of all submitted code, reports, slides, and artifacts (per Section VII of the Course Management Framework & Rubric).

## 2. Tools Used and Scope

| Tool | Purpose | Key Prompts / Tasks | Verification Performed by Team |
|---|---|---|---|
| Antigravity (Gemini-based coding assistant) | Pipeline scaffolding, refactoring, debugging | Refactoring `src/ml_v2/` (`FoldPreprocessor`, `StratifiedGroupKFold`, `Tab-AMTL`, `MultiLabel_Stacking`, `Platt Scaling`, patient-cluster bootstrap `B=2,000`), fixing OpenMP/Windows `HistGradientBoosting` runtime (`spw_cap=15.0`) | Executed all Python scripts locally; checked `assert` zero patient overlap across Train/Val/Test; audited all output CSVs in `outputs/tables/` and `report/tables/` |
| Antigravity (Gemini-based coding assistant) | Document & slide formatting | Generating IEEE-style paper draft (`IEEE_Paper_ML_PTBXL_MI.{md,html,docx}`), Vietnamese slides/transcript, `.docx` exports (`lxml` pure OOXML), and merging the 4 exam/appendix `.docx` files | Cross-checked every table value against saved CSV outputs; verified citations `[1]–[16]` against published metadata/DOIs; checked merged `.docx` integrity (`49/49` tables) |
| Antigravity (Gemini-based coding assistant) | Compliance & rubric pre-check | Running official `scripts/validate_submission.py` and `scripts/review_project.py` from `fossbk-spec/hmyt-project`, pinning `src/requirements.txt`, structuring `submission.json` and `report/references.bib` | Re-ran both scripts locally and reviewed every `PASS`/`WARN`/`FAIL` item honestly |

## 3. Prohibited Uses Not Performed
- No fabricated metrics, synthetic plots, or unexecuted experiment results.
- No invented references or unverified DOIs.
- No submission of real patient identifiable information (PII/PHI).
