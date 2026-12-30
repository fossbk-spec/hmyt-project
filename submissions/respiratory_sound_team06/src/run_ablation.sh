#!/bin/bash
# ==============================================================================
# 4 lenh ablation cho icbhi_train.py (giao thuc LODO, mo hinh co dien).
# Doi DATA_DIR va OUT_DIR cho dung voi Colab cua ban truoc khi chay.
# OUT_DIR phai GIONG HET ten thu muc --out ban da dung cho lan chay LODO truoc
# do, de moi dong ket qua gop chung vao mot file results.csv.
# ==============================================================================
set -e  # dung ngay neu mot lenh loi, de khong bo qua loi am tham

DATA_DIR=/content/respiratory_data   # <-- sua lai neu khac
OUT_DIR=results.csv                  # <-- sua lai neu lan truoc ban dat ten khac

echo "=== [1/4] Khong band-pass ==="
python icbhi_train.py --data "$DATA_DIR" --out "$OUT_DIR" \
    --models logreg,svm,rf --protocols lodo --seeds 1 \
    --no_bandpass

echo "=== [2/4] Chuan hoa theo dinh (peak) ==="
python icbhi_train.py --data "$DATA_DIR" --out "$OUT_DIR" \
    --models logreg,svm,rf --protocols lodo --seeds 1 \
    --norm peak

echo "=== [3/4] Chi benh nhan COPD (tach thiet bi khoi chan doan) ==="
python icbhi_train.py --data "$DATA_DIR" --out "$OUT_DIR" \
    --models logreg,svm,rf --protocols lodo --seeds 1 \
    --copd_only

echo "=== [4/4] Doi do dai cycle con 3.5s ==="
python icbhi_train.py --data "$DATA_DIR" --out "$OUT_DIR" \
    --models logreg,svm,rf --protocols lodo --seeds 1 \
    --dur 3.5

echo "=== Gom bang tong hop ==="
python icbhi_train.py --out "$OUT_DIR" --summary

echo "=== Hien 20 dong cuoi cua file ket qua that (de kiem tra truoc khi gui) ==="
python - <<'PYEOF'
import pandas as pd, os
out_dir = os.environ.get("OUT_DIR", "results.csv")
path = os.path.join(out_dir, "results.csv")
df = pd.read_csv(path)
print("Duong dan file that:", path)
print("Cac cot:", list(df.columns))
print(df.tail(20).to_string())
PYEOF
