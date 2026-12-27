# Tóm tắt bài làm

- **Đề tài:** Predicting Breast Cancer Outcomes 
- **Nhóm:** 33
- **Mô hình chính:** XGBoost, Gradient Boosting, Logistic Regression, 
- **Kết quả nổi bật (Independent Test, N = 20,005):**
  - **XGBoost:** Test ROC-AUC = **0.8226**, Test PR-AUC = **0.7404**, Brier Score = **0.1580**, F1-Score = **0.6693** (Recall = 68.7%, Specificity = 79.7% tại Youden's J* = 0.489)
  - **Gradient Boosting:** Test ROC-AUC = **0.8226**, Test PR-AUC = **0.7383**, Brier Score = **0.1579**, F1-Score = **0.6701** (Recall = 70.9%, Specificity = 77.4% tại J* = 0.473)
  - **Logistic Regression (Baseline EBM):** Test ROC-AUC = **0.8082**, Test PR-AUC = **0.7263**, Mortality Recall cao nhất = **73.1%**, Brier Score = **0.1640**, Calibration Slope = **1.010** (CITL = -0.0013)

## Cấu trúc thư mục

- `report/` — báo cáo dạng Word 
- `src/` — 'source.md' (đường link dẫn đến các file code được đề cập tại đây)
- `slides/` - slide thuyết trình

## Cách chạy lại (reproducibility)
Dataset: Incidence - SEER Research Data, 17 Registries, Nov 2024 Sub (2000-2022)
Tải dataset lên google drive cá nhân hoặc folder dự án
### Cài đặt môi trường (Local)
```bash
git clone [https://github.com/imissh3r-tester/hmyt-project.git](https://github.com/imissh3r-tester/hmyt-project.git)
cd hmyt-project/submissions/breast_cancer_nhom33
pip install -r requirements.txt
### 2. Chạy trực tiếp trên Google Colab (Khuyên dùng)
1. Mở lần lượt các file notebook trong thư mục `src/` bằng **Google Colab** (nhấn nút *"Open in Colab"* hoặc tải file `.ipynb` lên Google Drive và mở bằng Google Colaboratory)
2. Kết nối Google Drive (`drive.mount('/content/drive')`) và chỉnh lại biến đường dẫn file `.csv` (nếu cần).
3. Cài đặt bổ sung thư viện còn thiếu trong requirements.txt bằng lệnh sau tại cell đầu tiên (các thư viện phổ biến như `numpy`, `pandas`, `scikit-learn`, `xgboost`, `matplotlib`, `seaborn` đã có sẵn trên Colab): !pip install -q gdown imbalanced-learn statsmodels shap wandb 
