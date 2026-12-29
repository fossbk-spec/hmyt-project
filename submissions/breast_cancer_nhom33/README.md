# Tóm tắt bài làm

- **Đề tài:** Predicting Breast Cancer Outcomes
- **Nhóm:** 33
- **Mô hình chính:** XGBoost, Gradient Boosting, Logistic Regression
- **Kết quả nổi bật (Independent Test, N = 20,005):**
  - **XGBoost:** Test ROC-AUC = **0.8226**, Test PR-AUC = **0.7404**, Brier Score = **0.1580**, F1-Score = **0.6689** (Recall = 68.6%, Specificity = 79.7% tại Youden's J* = 0.489)
  - **Gradient Boosting:** Test ROC-AUC = **0.8226**, Test PR-AUC = **0.7383**, Brier Score = **0.1579**, F1-Score = **0.6701** (Recall = 70.9%, Specificity = 77.4% tại J* = 0.473)
  - **Logistic Regression (Baseline EBM):** Test ROC-AUC = **0.8082**, Test PR-AUC = **0.7263**, Mortality Recall cao nhất = **73.0%**, Brier Score = **0.1640**, Calibration Slope = **1.010** (CITL = 0.0022)

## Cấu trúc thư mục

- `report/` — báo cáo dạng Word, `APPENDIX.docx`, `docs/ai_disclosure_log.md`
- `src/` — 3 notebook (`eda.ipynb`, `preprocessing.ipynb`, `Model_selection.ipynb`)
- `slides/` — slide thuyết trình

## Cách chạy lại (Reproducibility)

### 1. Dữ liệu
- **Dataset:** Incidence - SEER Research Data, 17 Registries, Nov 2024 Sub (2000–2022)
- **Nguồn tải:** Đăng ký và tải hợp lệ theo DUA tại https://seer.cancer.gov/data/access.html
- Đặt file dữ liệu vào thư mục `data/` (nếu chạy local) hoặc Google Drive cá nhân (nếu chạy Colab).

### 2. Cài đặt môi trường (Local)
```bash
git clone [https://github.com/imissh3r-tester/hmyt-project.git](https://github.com/imissh3r-tester/hmyt-project.git)
cd hmyt-project/submissions/breast_cancer_nhom33
pip install -r requirements.txt
```
### 3. Thứ tự chạy
- Chạy lần lượt 3 files: eda.ipynb --> preprocessing.ipynb --> Model_selection.ipynb
