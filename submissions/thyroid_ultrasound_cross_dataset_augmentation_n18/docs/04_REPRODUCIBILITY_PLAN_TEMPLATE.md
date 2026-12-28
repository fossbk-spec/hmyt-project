# 04. Kế hoạch tái lập

> Dự án: **A Systematic Evaluation of Input Pipelines for Cross-Dataset Thyroid Nodule Classification**  
> Nhóm 18 — ET4248 Machine Learning in Healthcare (Lớp 176060) · ĐHBK Hà Nội (HUST)  
> Thành viên: MSSV `202414875`, MSSV `202414879` · GVHD: TS. Hoàng Quang Huy

| Mục đích | Bảo đảm người khác chạy lại được từ dữ liệu thô |
|---|---|
| Chuẩn đầu ra | CLO6 |
| Hạn | Kế hoạch M2; cập nhật M3 & M4 |

---

## Quản lý

**Quy ước nhánh và commit** (theo CONTRIBUTING hoặc quy ước riêng)

- **Quản lý mã nguồn:** Sử dụng Git theo nhánh chính `main` ổn định; các tính năng tiền xử lý mới, kiểm toán hoặc thực nghiệm lớn được phát triển và kiểm thử cục bộ (kèm unit test `unittest`) trước khi hợp nhất vào `main`.
- **Quy ước commit:** Thông điệp commit ngắn gọn, mô tả rõ phạm vi thay đổi (ví dụ: chuẩn bị dữ liệu/manifest, thêm profile tiền xử lý `p_square`/`p_percentile`/`p_nyul`/`hp20`, thêm script kiểm toán hoặc tính khoảng tin cậy).
- **Chính sách tách dữ liệu & artefact khỏi Git (`.gitignore`):** Dữ liệu ảnh thô (`data/`), trọng số checkpoint nặng (`outputs/models/`), manifest dẫn xuất và báo cáo nội bộ cục bộ không được commit lên GitHub để tránh phình kho lưu trữ và tuân thủ chính sách dữ liệu y tế; toàn bộ mã nguồn tạo manifest, fit tham số, huấn luyện và đánh giá đều nằm trong `scripts/` với đường dẫn tương đối tính từ thư mục gốc repository.

**Môi trường** (phiên bản Python, tệp khoá phiên bản)

Toàn bộ lệnh được thực thi từ thư mục gốc repository (`Thyroidxl-/`) trong môi trường ảo Python `.venv` (tham chiếu chi tiết tại [TRAINING_ENVIRONMENT_SETUP.md](../reports/TRAINING_ENVIRONMENT_SETUP.md)):

| Thành phần | Phiên bản đã xác minh | Ghi chú tái lập |
|---|---|---|
| **Hệ điều hành** | Windows (PowerShell) | Chạy qua `.\.venv\Scripts\python.exe -m ...` |
| **Python** | `3.12.5` | Môi trường ảo `.venv` |
| **PyTorch** | `2.15.0+cpu` *(hoặc bản CUDA tương ứng khi huấn luyện GPU)* | Khung huấn luyện ResNet-18 |
| **torchvision** | `0.29.2+cpu` | Trọng số ImageNet ResNet-18 (`resnet18-f37072fd.pth`) |
| **NumPy** | `2.5.4` | Tính toán mảng, `p_percentile`, `p_nyul`, bootstrap CI |
| **Pillow (PIL)** | `13.0.0` | Đọc ảnh, chuyển grayscale BT.601, crop, resize bilinear, padding |
| **Matplotlib** | `3.11.2` | Sinh biểu đồ QC tiền xử lý, reliability diagram, Grad-CAM |

- **Lưu ý đóng băng tham số:** Phiên bản gói, mã băm manifest (`manifest_sha256`), cấu hình thử nghiệm và đường dẫn file Nyúl landmarks (`outputs/preprocessing/nyul_landmarks.json`) được ghi kèm trong provenance/registry của mỗi lượt chạy (`scripts/training/provenance.py`).

**Từ điển dữ liệu** (vị trí và người cập nhật; xem `data/data_dictionary.csv`)

- Dự án sử dụng hai manifest chuẩn hóa có cấu trúc bảng cố định do mã nguồn sinh tự động (`scripts/data_loading/build_canonical_manifests.py`), không chỉnh sửa tay:
  - `outputs/extracted/thyroidxl_canonical_manifest.csv` (`11.635` dòng × `24` cột: `dataset`, `sample_id`, `patient_id`, `label`, `source_partition`, `derived_partition`, `rel_image_path`, `image_width`, `image_height`, `image_sha256`, `box_x0..y1`, `box_width/height`, `pad_x0..y1`, `pad_width/height`, `yolo_raw`, `is_exact_duplicate`).
  - `outputs/extracted/tn5000_canonical_manifest.csv` (`5.000` dòng × `30` cột: bổ sung `rel_image_zip_path`, `xml_width/height`, `dim_mismatch`, `raw_xmin..ymax`, `primary_eval`, `exclusion_reason`).
- Mô tả đầy đủ từng biến, định dạng, miền giá trị và chính sách khuyết/ngoại lai được tài liệu hóa trong [02_DATA_AUDIT_TEMPLATE.md](../docs/02_DATA_AUDIT_TEMPLATE.md) và [FOLDER_STRUCTURE.md](../FOLDER_STRUCTURE.md). Người duy trì cập nhật: MSSV `202414875` & `202414879` (Nhóm 18).

---

## Thực thi

**Trình tự chạy** (lệnh và notebook theo thứ tự)

Mọi bước chạy đều thực hiện qua module Python (`python -m`) từ thư mục gốc repository, không dùng đường dẫn tuyệt đối cá nhân trong mã nguồn:

```powershell
# Bước 1: Kiểm toán cấu trúc archive TN5000 (chỉ đọc, không giải nén sửa file nguồn)
.\.venv\Scripts\python.exe -m scripts.audits.audit_tn5000_archive

# Bước 2: Tạo hai canonical manifest bất biến từ dữ liệu thô (ThyroidXL + TN5000_forReview.zip)
.\.venv\Scripts\python.exe -m scripts.data_loading.build_canonical_manifests

# Bước 3: Fit và đóng băng các mốc biểu đồ Nyúl CHỈ trên 7.635 ảnh ThyroidXL train
.\.venv\Scripts\python.exe -m scripts.preprocessing.fit_nyul_landmarks

# Bước 4: Chạy unit test tiền xử lý, smoke test pipeline và tạo bộ ảnh QC trực quan
.\.venv\Scripts\python.exe -m unittest scripts.preprocessing.test_preprocess_v20 scripts.preprocessing.test_preprocessing_screening scripts.training.test_preprocessing_screening -v
.\.venv\Scripts\python.exe -m scripts.preprocessing.verify_cross_dataset_preprocess
.\.venv\Scripts\python.exe -m scripts.training.sanity_check_pipeline

# Bước 5 (Tùy chọn QC): Tạo gallery kiểm tra bộ lọc thông cao Gaussian (chỉ trên validation/train)
.\.venv\Scripts\python.exe -m scripts.preprocessing.visualize_highpass_screening --partition validation --sigmas 3 5 7
.\.venv\Scripts\python.exe -m scripts.preprocessing.visualize_highpass_screening --partition train --sigmas 15 20 --output-dir outputs/preprocessing/highpass_train_sigma15_20

# Bước 6: Huấn luyện mô hình & chọn checkpoint/ngưỡng Youden-J CHỈ trên ThyroidXL train/validation
# (Ví dụ: screening v2.0 hoặc chạy từng cấu hình với scripts.training.train)
.\.venv\Scripts\python.exe -m scripts.training.run_preprocessing_screening --seed 42 --dry-run
.\.venv\Scripts\python.exe -m scripts.training.run_preprocessing_screening --seed 42

# Bước 7: Đánh giá sau khóa (Post-Lock Evaluation) trên ThyroidXL internal test (N=2.094) và TN5000 primary (N=999)
.\.venv\Scripts\python.exe -m scripts.training.run_preprocessing_screening --seed 42 --evaluate-tn5000
```

**Hạt giống ngẫu nhiên** (mặc định 42)

- Tất cả lượt chạy cố định hạt giống ngẫu nhiên cho Python `random`, `numpy`, và `torch` (CPU/CUDA) trong `scripts/training/train.py`.
- **Bộ hạt giống đa seed (5 seed/cấu hình × 10 cấu hình = 50 lượt chạy chính):**
  - `P_base` (Baseline chữ nhật), `P_square` (Crop vuông pixel thực), `P_square + HP20` (Crop vuông + Gaussian high-pass $\sigma = 20$): **`[3, 4, 5, 42, 123]`** (5 seed ghép cặp giữa không augmentation và có augmentation).
  - `P_percentile` (Percentile clipping `p1–p99`): **`[6, 7, 8, 9, 10]`** (5 seed ghép cặp).
  - `P_nyul` (Chuẩn hóa biểu đồ Nyúl): **`[11, 12, 13, 14, 15]`** (5 seed ghép cặp).
  - Thí nghiệm ablation từng nhóm augmentation (5 cấu hình, 5 epoch) và screening 1-seed: mặc định **`seed = 42`**.
- **Hạt giống bootstrap:** Cố định seed cho quá trình lấy mẫu lặp `10.000` lần (patient-clustered bootstrap trên 739 bệnh nhân test ThyroidXL) và `2.000` lần (stratified bootstrap trên TN5000) để khoảng tin cậy 95% có thể tái lập chính xác.

**Kết quả chạy lại trên máy sạch** (ai chạy, ngày, kết quả, khác biệt)

- **Người thực hiện kiểm tra chéo:** Hai thành viên Nhóm 18 (MSSV `202414875` & `202414879`) cùng thực thi kiểm tra trên hai nhánh pipeline độc lập (Hướng 1: crop chữ nhật + chuẩn hóa cường độ; Hướng 2: crop vuông pixel thực + lọc thông cao Gaussian) từ cùng bộ manifest chuẩn hóa và kho mã nguồn.
- **Thời điểm xác minh:** Giai đoạn 08/12/2026 – 13/12/2026 (kiểm thử unit test 13/13 ca đạt, smoke test `sanity_check_pipeline` đạt, QC trực quan tiền xử lý khớp hoàn toàn, và chạy kiểm tra lại đánh giá sau khóa trên ThyroidXL test & TN5000).
- **Kết quả & khác biệt ghi nhận:**
  - Việc tạo lại manifest (`build_canonical_manifests.py`) và fit mốc Nyúl (`fit_nyul_landmarks.py`) tái lập chính xác 100% số dòng (`11.635` ThyroidXL, `5.000` TN5000 với `999` primary) và bộ 7 mốc Nyúl đóng băng `[43, 66, 87, 112, 137, 163, 210]`.
  - **Khác biệt kỹ thuật minh bạch đã ghi nhận:** Giữa Hướng 1 (`P_base`, batch size 32) và Hướng 2 (`P_square`, `P_square + HP20`) có sự khác biệt về cấu hình batch size giữa hai đợt chạy nên nhóm không gán toàn bộ chênh lệch giữa Hướng 1 và Hướng 2 cho duy nhất yếu tố hình học crop; trong khi so sánh nội bộ Hướng 2 (`P_square` vs. `P_square + HP20`) và so sánh ghép cặp không/có augmentation trong từng hướng hoàn toàn đồng nhất cấu hình.

---

## Tiêu chí đạt

- [x] Thành viên khác (không viết trực tiếp module đó) chạy lại được toàn bộ trình tự tạo manifest, QC tiền xử lý, kiểm thử đơn vị và đánh giá từ dữ liệu thô qua lệnh chuẩn `python -m`.
- [x] Có tài liệu cài đặt môi trường và danh sách lệnh đầy đủ ([TRAINING_ENVIRONMENT_SETUP.md](../reports/TRAINING_ENVIRONMENT_SETUP.md), [scripts/README.md](../scripts/README.md)).

## Lỗi thường gặp (đã phòng tránh)

- Không sửa dữ liệu ảnh, nhãn hay manifest bằng tay ngoài mã nguồn (các trường hợp lỗi như `004092` hay 35 cặp trùng byte đều được gắn cờ tự động qua mã).
- Không ghi cứng đường dẫn tuyệt đối của máy cá nhân vào pipeline huấn luyện và đánh giá (`scripts/data_loading/`, `scripts/preprocessing/`, `scripts/training/`).
