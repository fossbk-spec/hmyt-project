#!/usr/bin/env bash
# Tái lập toàn bộ kết quả từ dữ liệu thô. Cách dùng (trong thư mục bài nộp): bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"

pip install -r requirements.txt

# 1. Tải dữ liệu NHANES 2021-2023 từ CDC, ghi mã SHA-256
python src/download_data.py
python src/make_checksums.py

# 2. Kiểm toán dữ liệu, từ điển biến, test chống rò rỉ
python src/data_audit.py
python src/make_data_dictionary.py
python tests/test_pipeline.py

# 3. Huấn luyện, so sánh kịch bản A/B/C, kiểm tra rò rỉ
python src/run_analysis.py --scenario A
python src/run_ablation.py
python src/leakage_checks.py --n-perm 100

# 4. Learning curve và SHAP
python src/run_learning_curve.py --scenario A
python src/run_shap.py
python src/run_shap_all_models.py
python src/run_shap_cases.py --scenario A

# 5. Gom mọi kết quả vào results/
mkdir -p results
cp -r reports/. results/
echo "Xong. Kết quả nằm trong results/"
