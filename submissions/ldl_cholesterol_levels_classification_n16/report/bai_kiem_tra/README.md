# Can Non-Invasive Features Classify LDL Cholesterol Levels? Comparing Machine Learning models in NHANES 2021–2023

# Tóm tắt bài làm

- **Đề tài:** Phân loại 5 mức LDL-Cholesterol bằng học máy trên NHANES 2021–2023
- **Nhóm:** n16
- **Mô hình chính:** Logistic Regression (CV macro-F1 cao nhất ở kịch bản A)
- **Kết quả nổi bật:** test macro-F1 = 0,9508 (kịch bản A, có lipid); 0,2821 (kịch bản C, không xâm lấn, CatBoost)

## Cấu trúc thư mục

- `report/`: báo cáo, hình, `references.bib`, `bai_kiem_tra/`
- `src/`: mã nguồn
- `tests/`: kiểm thử
- `results/`: notebook và bảng kết quả
- `data/`: `CHECKSUMS.txt` (dữ liệu thô không commit)
- `docs/`: DMP, nhật ký AI
- `slides/`: slide thuyết trình

## Cách chạy lại (reproducibility)

| Bài | File | Ngày nộp gốc | Nơi nộp gốc | SHA/link gốc | Ghi chú |
|---|---|---|---|---|---|
| KT1 | kiem_tra_lan_1.pdf | 26/12/2026 | MS Teams + Drive 02 Report/ | [Drive](https://drive.google.com/drive/folders/1MKbuZvSa_uLzBbvD9zeDFFS84l4qYJWS) | |
| KT2 | kiem_tra_lan_2.md | 26/12/2026 | gd6-evaluation-xai | 383c7f158e00bd667c2e7d40fbab5adbf200d797 | |
| KT3 | kiem_tra_lan_3.md | 26/12/2026 | gd6-evaluation-xai | ff68efb93fd7bbcd229ad17ff8305cc18cfe0c24 | |
| KT3 | kiem_tra_lan_3.md (cập nhật) | 29/12/2026 | gd6-evaluation-xai | 53cff8c463a83a37cfcc8825c6f39f2d0d3e6d1c | |
## 1. Môi trường

Python 3.12 (nhóm chạy với Python 3.12.10). Chạy trong thư mục bài nộp:

```sh
python -m venv .venv
source .venv/bin/activate          # Git Bash trên Windows: source .venv/Scripts/activate
pip install -r requirements.txt
```

## 2. Dữ liệu

`src/download_data.py` tự tải các tệp NHANES chu kỳ 2021–2023 từ CDC (https://wwwn.cdc.gov/nchs/nhanes/) vào `data/raw/`.

- **Nguồn gốc:** Bộ dữ liệu khảo sát dinh dưỡng và sức khỏe quốc gia Hoa Kỳ CDC/NCHS NHANES chu kỳ 2021–2023 (các tệp `.xpt` hậu tố `_L`: `DEMO`, `BMX`, `TRIGLY`, `TCHOL`, `HDL`, `SMQ`, `PAQ`, `SLQ`, `BPXO`, và tùy chọn `BIOPRO`). Bản tham khảo cấu trúc trên Kaggle: `rasikaekanayakadevlk/ldl-cholesterol-and-lifestyle-nhanesbased-dataset`.
- **Cỡ mẫu:** Từ 3,996 người tham gia có dữ liệu trong `TRIGLY_L` (mẫu nhịn ăn buổi sáng) sau làm sạch còn **3,115 người lớn** với **62 đặc trưng** (4 biến lipid, gồm cả `LBXTLG_log`, và 58 biến không lipid).
- **Biến chính & phân bố nhãn:** Biến mục tiêu `ldlc_level` được tạo từ `LBDLDL` bằng `np.digitize` theo các ngưỡng `[100, 130, 160, 190]` mg/dL:
  - Lớp 0 (`Optimal`): 1,344 mẫu (43.1%)
  - Lớp 1 (`Near optimal`): 941 mẫu (30.2%)
  - Lớp 2 (`Borderline high`): 566 mẫu (18.2%)
  - Lớp 3 (`High`): 209 mẫu (6.7%)
  - Lớp 4 (`Very high`): 55 mẫu (1.8%)
- **Giấy phép:** Dữ liệu mở công khai của NCHS/CDC (tuân thủ quy định không cố gắng tái nhận diện người tham gia). Giấy phép bản Kaggle tham khảo: [CC0 1.0 Universal (Public Domain Dedication)](https://creativecommons.org/publicdomain/zero/1.0/).

## 3. Lệnh tái lập

```sh
bash run_all.sh
```

Khoảng 144 phút trên máy của nhóm (Windows, Git Bash, CPU). Seed cố định 42.

### Thứ tự chạy

`run_all.sh` chạy lần lượt các bước dưới đây. Dữ liệu phải được tải trước các bước còn lại.

### Sản phẩm của từng lệnh

| Lệnh (trong `src/`) | Sinh ra |
|---|---|
| `download_data.py` | `data/raw/*.xpt` |
| `make_checksums.py` | `data/CHECKSUMS.txt` |
| `data_audit.py` | `reports/audit/` |
| `make_data_dictionary.py` | `data/data_dictionary.md` |
| `run_analysis.py` | `reports/analysis/` |
| `run_ablation.py` | `reports/ablation/` (kịch bản A/B/C và độ nhạy) |
| `leakage_checks.py` | `reports/leakage/` |
| `run_learning_curve.py` | `results/learning_curve/` |
| `run_shap.py`, `run_shap_all_models.py` | `reports/shap/` |
| `run_shap_cases.py` | `results/shap_cases/` |

`ldl_common.py` là mã dùng chung, không chạy trực tiếp. `run_all.sh` chép `reports/` sang `results/`.

### Tham số tuỳ chọn

```sh
python src/leakage_checks.py --n-perm 1000   # tăng số lần hoán vị nhãn (mặc định 100)
```

## 4. Kiểm chứng tái lập thành công

| Kết quả | Giá trị mong đợi |
|---|---|
| Learning curve, Logistic Regression | train 0,9892; validation 0,9622 |
| Logistic Regression, kịch bản A, test macro-F1 | 0,9508 |
| Random Forest, kịch bản A, test macro-F1 | 0,8864 |
| CatBoost, kịch bản C, test macro-F1 | 0,2821 |

(https://creativecommons.org/publicdomain/zero/1.0/); dữ liệu có nguồn gốc từ NHANES.
- **Mã nguồn:** xem file [LICENSE](LICENSE).
