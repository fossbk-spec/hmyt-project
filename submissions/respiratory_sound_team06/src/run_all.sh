#!/usr/bin/env bash
# Tái lập toàn bộ kết quả bằng một lệnh:
#   bash src/run_all.sh <DATA_DIR> [OUT_DIR]
# DATA_DIR chứa audio_and_txt_files/, ICBHI_Challenge_diagnosis.txt, ICBHI_challenge_train_test.txt.
# Chạy nhanh chỉ mô hình cổ điển (không cần torch):  MODELS=logreg,svm,rf bash src/run_all.sh <DATA_DIR>
set -euo pipefail
DATA=${1:?"Cách dùng: bash src/run_all.sh <DATA_DIR> [OUT_DIR]"}
OUT=${2:-runs_repro}
SRC=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-python}
MODELS=${MODELS:-logreg,svm,rf,cnn,crnn}
CLASSIC=logreg,svm,rf

# 1) Cấu hình chính (seed 0): LODO + official
$PY "$SRC/icbhi_train.py" --data "$DATA" --out "$OUT" --models "$MODELS" --protocols lodo,official --seeds 1
# 2) Ablation SpecAugment (chỉ mô hình học sâu)
if [[ $MODELS == *cnn* ]]; then
  $PY "$SRC/icbhi_train.py" --data "$DATA" --out "$OUT" --models cnn,crnn --protocols lodo,official --seeds 1 --no_specaugment
fi
# 3) Official split bỏ bệnh nhân 156/218 khỏi train
$PY "$SRC/run_official_disjoint.py" --data "$DATA" --out "$OUT" --models "$MODELS" --protocols official_disjoint --seeds 1
# 4) Ablation tiền xử lý: thư mục riêng để không trộn vào hình của cấu hình chính
for FLAG in "--no_bandpass" "--norm peak" "--copd_only"; do
  $PY "$SRC/icbhi_train.py" --data "$DATA" --out "${OUT}_ablation" --models "$CLASSIC" --protocols lodo --seeds 1 $FLAG
done
# 3,5 s: tag không chứa --dur nên bắt buộc dùng thư mục riêng
$PY "$SRC/icbhi_train.py" --data "$DATA" --out "${OUT}_dur35" --models "$CLASSIC" --protocols lodo --seeds 1 --dur 3.5
# 5) Bảng tổng hợp và hình
$PY "$SRC/icbhi_train.py" --summary --out "$OUT"
$PY "$SRC/make_figures.py" --csv "$OUT/results.csv" --out "$OUT/figs"
