#!/bin/sh
# Chạy toàn bộ phân tích. Cách dùng:  sh run_all.sh <thư mục chứa results_*.zip> <thư mục ra>
RES=${1:-results}; OUT=${2:-out}
python 01_metrics_per_seed.py --results "$RES" --out "$OUT" && python 02_stats_tests.py --results "$RES" --out "$OUT"
