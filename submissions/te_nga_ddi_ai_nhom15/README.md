# Tóm tắt bài làm

- **Đề tài:** Machine learning prediction of fall risk through polypharmacy and drug-drug interaction
- **Nhóm:** nhom15
- **Mô hình chính:** Logistic Regression L2
- **Kết quả nổi bật:** ROC-AUC=0.744; PR-AUC=0.194

## Cấu trúc thư mục

- `report/` — báo cáo (PDF hoặc Markdown)
- `src/` — mã nguồn (notebook/script)
- `slides/` — slide thuyết trình (nếu có)

## Cách chạy lại (reproducibility)


|Bài|File|Ngày nộp gốc|Nơi nộp gốc|SHA/link gốc|Ghi chú|
|---|---|---|---|---|---|
|KT1|kiem_tra_lan_1.pdf|27/12|Google drive|https://drive.google.com/drive/folders/18Qcc4Xf4UjB-99VeBIu1YrKjrUeBxH6H|KT1 được làm ra giấy, cho đến hôm nay mới tổng hợp lại thành pdf|
|KT2|kiem_tra_lan_2.md|14/11|gd5-proposed-model|c2cbfb2c5d398460cafb9cd13ec1a1111957467b||
|KT3|kiem_tra_lan_3.md|27/12|gd6-evaluation-xai|620b9129bf865a713343d5a33a2a4e238e125e91|

## 1. Môi trường

Python 3.13 (phát triển và kiểm chứng trên 3.13.18).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Dữ liệu

Tải 3 file sau từ NHANES chu kỳ 2001–2002 bằng code download_nhanes.py, đặt vào thư mục `nhanes/`
nằm cạnh các script:

```
fallml/
├── nhanes/
│   ├── DEMO_B.xpt          Nhân khẩu học
│   ├── BAQ_B.xpt           Bộ câu hỏi thăng bằng (kết cục)
│   └── RXQ_RX_B.xpt        Thuốc kê đơn
├── nhanes_pipeline.py
├── requirements.txt
└── ...
```

Mọi script tự tìm thư mục `nhanes/` nên **không cần truyền `--data`**.
Nếu đặt dữ liệu ở nơi khác thì thêm `--data /đường/dẫn/tới/thư-mục`.

## 3. Lệnh tái lập

```bash
python download_nhanes.py        # 25 s
python nhanes_pipeline.py        # 22 s
python nhanes_eda.py             #  4 s
python train_fall_model.py       #  2 s
python threshold_tuning.py       #  2 s
python calibration_check.py      #  4 s
python acb_score.py              #  4 s
python ablation_study.py         # 72 s
python model_benchmark.py        # 75 s
```

Tổng khoảng 3 phút trên 2 nhân CPU, không cần GPU.

### Thứ tự chạy

Tám script trên **độc lập với nhau**: mỗi script tự dựng lại tập dữ liệu
từ ba file `.xpt`, nên chạy theo thứ tự nào cũng được.

Ràng buộc duy nhất: `predict_fall_risk.py` cần `fall_risk_model.joblib`
do `train_fall_model.py` sinh ra, nên phải chạy `train_fall_model.py` trước.

### Sản phẩm của từng lệnh

| Lệnh | Sinh ra |
|---|---|
| `download_nhanes.py` | `nhanes/BAQ_B.xpt`, `nhanes/DEMO_B.xpt`, `nhanes/RXQ_RX_B.xpt` |
| `nhanes_pipeline.py` | `output_nhanes/nhanes_model_dataset.csv`, `class_associations.csv`, `pair_interactions.csv` |
| `nhanes_eda.py` | `eda_output/` — 6 bảng CSV (`01_cohort_flow` … `06_pair_counts`) và 6 hình PNG |
| `train_fall_model.py` | `fall_risk_model.joblib` |
| `threshold_tuning.py` | `output_nhanes/threshold_results.csv` |
| `calibration_check.py` | `output_nhanes/calibration_metrics.csv`, `calibration_curve.png` |
| `acb_score.py` | `output_nhanes/acb_results.csv`, `acb_per_person.csv`, `acb_drug_matches.csv` |
| `ablation_study.py` | `output_nhanes/ablation_study.csv` |
| `model_benchmark.py` | `output_nhanes/model_benchmark.csv` |

### Tham số tuỳ chọn

```bash
python nhanes_pipeline.py --keep-vestibular     # giữ thuốc trị chóng mặt (mặc định: loại)
python train_fall_model.py --recall-target 0.9  # đổi mục tiêu độ nhạy (mặc định 0.80)
python ablation_study.py --repeats 20 --boot 2000   # tăng số lần lặp CV và bootstrap
```

## 4. Kiểm chứng tái lập thành công

`train_fall_model.py` phải in ra đúng bốn dòng sau:

```
[train] cycles: 2001-2002 | n=3471 | falls=264 (7.6%)
[cv]    ROC-AUC 0.745 ± 0.004 | PR-AUC 0.196 | Brier 0.0666 (no-skill 0.0703)
[cut]   high-risk threshold = 0.054 -> recall 80%, precision 13%, flags 48% of people
        sensitivity 80.3% | specificity 55.0% | PPV 12.8% | NPV 97.1% | accuracy 56.9%
```
(Điền các bước để giảng viên/TA chạy lại được kết quả — thư viện cần cài,
lệnh chạy, dataset lấy ở đâu.)
