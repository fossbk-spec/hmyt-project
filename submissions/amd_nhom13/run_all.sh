#!/usr/bin/env bash
# Chạy lại toàn bộ thực nghiệm: cài thư viện, tải ODIR-5K, huấn luyện, đánh giá, lưu kết quả.
set -euo pipefail
cd "$(dirname "$0")"
python -m pip install -r requirements.txt
python -m jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=-1 \
  src/AMD_ODIR5K_ResNet18_CBAM_FocalLoss_Thuc_nghiem.ipynb
