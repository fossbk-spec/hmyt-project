# Bài kiểm tra lần 3 --- team06 --- respiratory_sound

- Fork: https://github.com/MountTung/hmyt-project · Nhánh: gd6-evaluation-xai
- Thành viên (MSSV) và vai trò: 20233986 (y văn, research gap, báo cáo); 20233952 (huấn luyện mô hình)
- SHA nộp KT2: 286139f28292bbbd1f0d8a33b92f9ce8d7423d41 (commit chứa đúng nội dung bản đã nộp; phần Header của bản nộp ghi 17b69592f752b3fe01476f419781b53fc2a3248c, xem E1 mục 17) · Link KT1 trên Drive: https://drive.google.com/drive/folders/117KQWGM87S7dFVy8S4U5zxuF5g_7afry

Thư mục nộp: `submissions/respiratory_sound_team06/`. Đường dẫn file:dòng bên dưới tính từ thư mục này, theo bản mã đã thêm `assert` (commit 6df0d1e).

## 0. Nối Bài kiểm tra 1 và 2

### 0.1. Truy vết cam kết

| Cam kết | Nguồn | Nội dung đã cam kết | Hiện trạng | Bằng chứng |
|---|---|---|---|---|
| Bài toán (quần thể, X, Y) | KT1 Phần I | Mọi lứa tuổi 0,25–93; X = một chu kỳ thở; Y = 4 lớp; phân loại đa lớp có giám sát; bối cảnh sàng lọc tuyến đầu/telehealth | Giữ X, Y. Chưa đánh giá trong bối cảnh tuyến đầu; chu kỳ vẫn cắt bằng chú thích tay | `src/icbhi_train.py:116` (nhãn), `:186` (đặc trưng) |
| Metric chính + lý do FP/FN | KT1 Phần I | Sensitivity (FN nguy hiểm hơn FP), kèm ICBHI Score | **Đã đổi** sang ICBHI Score là metric chính (0.2 #1); Se vẫn được báo cáo | KT2 B1; `results/runs_team06_v2/results.csv` cột `se`, `icbhi` |
| Gap KT1-1: giao thức không so sánh được | KT1 II.2 | Chia theo bệnh nhân | Đạt một phần: LODO rời nhau theo bệnh nhân; official split của ICBHI vẫn chung 2 bệnh nhân (đã đo ảnh hưởng, xem A3) | `src/icbhi_train.py:233-253` |
| Gap KT1-2: lớp thiểu số yếu | KT1 II.2 | Cải thiện/báo cáo Wheeze, Both | Đã báo cáo recall từng lớp; **chưa giải quyết** (CRNN official: Wheeze 34,0; Both 25,2) | `results.csv` cột `rec_*` |
| Gap G1: đánh giá thiết bị chưa thấy | KT1 gap 3 / KT2 A3 | LODO, gộp Littmann, cặp AKG↔Litt3200, mốc hằng số 50 | LODO và mốc 50: xong. Gộp Littmann, cặp AKG↔Litt3200: **chưa chạy** | `results.csv` (fold `lodo_*`) |
| Gap G2: so sánh cổ điển, CNN, CRNN cùng giao thức | KT2 A3 | 5 họ mô hình, cùng fold | Xong, seed 0 | 25 dòng tag `spec=1` trong `results.csv` |
| Gap G3: ảnh hưởng tiền xử lý | KT2 A3 | band-pass, chuẩn hóa, sr/độ dài, COPD-only | Band-pass, peak norm, COPD-only: có file (chỉ mô hình cổ điển). 3,5 s: có file từ lần chạy lại 27/12. Đổi sampling rate: **chưa chạy** | `results/runs_team06/results.csv`, `results/runs_repro_dur35/results.csv` |
| Baseline | KT1 II.2 | LR/SVM, CatBoost, CNN 2D; sau đó CRNN, AST fine-tune | LR, SVM, CNN, CRNN: xong; thêm RF. **CatBoost và AST chưa chạy** | `src/icbhi_train.py:345-363`, `:417` |
| Cách chia tập / leakage | KT1 Phần IV | Chia theo patient_id; fit chỉ trên train; `assert isdisjoint` | Chia và fit: đạt. `assert` **trước đây chưa có**, thêm ở bài này | `src/icbhi_train.py:227-230, 241, 252, 349, 431-433` |
| Tiền xử lý wavelet | KT1 Phần IV | Khử trôi đường nền bằng DWT | **Không làm**; chỉ band-pass | `src/icbhi_train.py:154-158` |
| Giảm nguy cơ PROBAST+AI miền 1 | KT2 C3 | Cặp AKG↔Litt3200 và đối chứng COPD-only | COPD-only: xong. Cặp AKG↔Litt3200: **chưa chạy** | `src/icbhi_train.py:557-560`; `runs_team06/results.csv` tag `copd=1` |
| Đường calibration, CI cho AUC/Brier | KT2 C4 mục 8 | Bổ sung | **Chưa làm** (có AUC, Brier, slope) | `src/icbhi_train.py:315` |
| Datasheet đầy đủ, manifest từng file audio | KT2 C4 mục 1, 2 | Datasheet đầy đủ trước Final (tuần 14) | Có datasheet trong phụ lục; **chưa có manifest** | `report/Phu_luc_FAIR_TRIPOD_PROBAST.docx` |

### 0.2. Sổ thay đổi và đính chính

| # | Thay đổi / đính chính | So với | Lý do | Bằng chứng |
|---|---|---|---|---|
| 1 | Metric chính Sensitivity → ICBHI Score | KT1 I / KT2 B1 | Se một mình không phạt báo động giả; ICBHI là metric của challenge nên so được với y văn. Đây là đổi sau KT1, nên E1 báo cả hai | KT2 B1 |
| 2 | Band-pass 50–1800 Hz → 50–1900 Hz | KT1 IV | Theo mã đã chạy | `src/icbhi_train.py:154` |
| 3 | Bỏ bước wavelet | KT1 IV | Không được cài đặt | `src/icbhi_train.py:186-219` |
| 4 | Độ dài 5–8 s → 5,0 s; chu kỳ ngắn được **lặp lại** cho đủ, không đệm số 0 | KT1 I | Theo mã | `src/icbhi_train.py:161-166` |
| 5 | Chưa chạy CatBoost và AST | KT1 II.2 | Không có kết quả | `results.csv` cột `model` |
| 6 | Ma trận y văn không đạt quy tắc KT1: phần lớn là arXiv/hội nghị, không có cột XAI | KT1 II.1 / KT2 A2 | Tự phát hiện | KT2 A2 (xem B5) |
| 7 | **Sai:** R6 "giảm 0,88 khi không có metadata". Đúng: 0,88 là mức giảm khi thiếu riêng thông tin **thiết bị**; bỏ toàn bộ metadata còn 63,21 (giảm 0,33) | KT2 A2 | Đối chiếu bài gốc | arXiv:2406.06786, Table 5, Table 6 |
| 8 | **Sai:** tập train COPD-only "1.389–5.129 chu kỳ". Đúng: 1.389–5.217 | KT2 B2 | Đối chiếu file kết quả | `runs_team06/results.csv` tag `copd=1`, cột `n_train` |
| 9 | **Làm rõ:** câu "mô hình sâu có AUC cao nhất" đúng ở LODO (CNN 0,665; CRNN 0,671), nhưng ở official split chỉ đúng với CRNN (0,693); CNN 0,630 thấp hơn SVM 0,677 và logreg 0,653 | KT2 B1, A3 | Đối chiếu file kết quả | `runs_team06_v2/results.csv` cột `auc_macro_ovr` |
| 10 | **Mã trên repo tại KT2 và đến e7d8027 không phải mã đã sinh số liệu:** `icbhi_train.py` 497 dòng, không có `--no_specaugment`, AUC, Brier. Đã đưa bản 582 dòng (SHA-256 `990986ea…1338`) và hai file kết quả lên repo | KT2 B1, C3 | Lỗi quản lý phiên bản (D5) | commit cd53a31 |
| 11 | Số dòng mã ghi ở KT2 C3 không còn đúng: lọc COPD ở dòng 557-560, band-pass và chuẩn hóa ở 201-208 | KT2 C3 | Mã đổi | `src/icbhi_train.py` |
| 12 | Thêm `assert` rời nhau theo bệnh nhân; official split chỉ được phép chung {156, 218} | KT1 IV | Cam kết chưa làm | `src/icbhi_train.py:222-252, 432` |
| 13 | Checklist TRIPOD+AI nằm ở `src/tripod_ai_probast_ai.md`, không phải `report/` | KT2 C2 | Sai đường dẫn | cây thư mục |
| 14 | KT2 còn chỗ chưa điền: query tìm kiếm thêm, kết quả R9, "KIỂM TRA" ở R4, người phụ trách ở B4 | KT2 A1, A2, B4 | Tự phát hiện | KT2 |
| 15 | Bỏ họ tên đầy đủ khỏi README, báo cáo, phụ lục, bài báo, slide; sửa MSSV ghi nhầm `20233985` → `20233952` trong `Report.docx`. **Lịch sử Git cũ vẫn còn họ tên** | Quy định CONTRIBUTING | Bảo vệ định danh | commit d188a04 |
| 16 | Gỡ PDF bài báo tham khảo (RespireNet) khỏi repo; vẫn còn trong lịch sử | Quy định bản quyền | Không được commit PDF tham khảo | commit eff598f |
| 17 | **Sai:** Header bản KT2 đã nộp ghi SHA 17b6959, là commit bản nháp ngày 16/11, chưa có số kết quả. Nội dung bản nộp khớp commit 286139f (12/12) | KT2 Header | So file .docx đã nộp với hai commit | commit 17b6959, 286139f |

## A. Pipeline end-to-end và tái lập

### A1. Bản đồ pipeline

```mermaid
flowchart LR
  A["ICBHI Kaggle v2<br/>920 wav+txt, 126 BN"] --> B["load_cycles<br/>6.898 chu kỳ + nhãn"]
  S["Split chính thức"] --> B
  B --> C["4 kHz, band-pass 50-1900,<br/>cắt chu kỳ, 5 s (tham số cố định)"]
  C --> D["Vector 90 chiều"]
  C --> E["log-Mel 64x157"]
  B --> F["Fold: official, LODO x4<br/>assert rời bệnh nhân"]
  F --> G["LogReg, SVM, RF<br/>scaler fit trên train"]
  F --> H["CNN, CRNN<br/>val = 15% BN của train"]
  D --> G
  E --> H
  G --> I["results.csv<br/>Se, Sp, ICBHI + CI, AUC, Brier, slope"]
  H --> I
  I --> J["Hình, bảng trong bài báo"]
```

| Bước | Script | Đầu vào | Đầu ra (phiên bản/checksum) | Nhánh | Phụ trách |
|---|---|---|---|---|---|
| Tải dữ liệu | lệnh `kaggle` | Kaggle v2, ngày 11/10/2026 | zip `631ff3c4…0005`; split `40754094…910f` | ngoài repo | 20233986 |
| EDA | `src/icbhi_deep_eda.py` | wav, txt, chẩn đoán | hình, `lodo_feasibility.csv` | gd5 (file thêm 12/12) | 20233986 |
| Nạp + tiền xử lý + đặc trưng | `src/icbhi_train.py:90-219` | dữ liệu thô | cache `feat_*.npz` (`b3fe47cc…1760`) | gd5 → gd6 | 20233952 |
| Huấn luyện + đánh giá | `src/icbhi_train.py:222-477` | cache | `results/runs_team06_v2/results.csv` (`742600de…3396`) | gd5 → gd6 | 20233952 |
| Ablation | `src/run_ablation.sh` | cache | `results/runs_team06/results.csv` (`fce1c201…6ebe`) | gd6 | 20233952 |
| Official bỏ 156/218 | `src/run_official_disjoint.py` | cache | 5 dòng `official_disjoint` trong `results/runs_repro/results.csv` | gd6 | 20233986 |
| Hình và bài báo | `src/make_figures.py`, `report/paper.pdf` | `results.csv` | hình, bài báo | gd7 | 20233986 |

### A2. Điểm kiểm soát

| Bước phụ thuộc dữ liệu | Fit trên tập nào | file:dòng |
|---|---|---|
| StandardScaler (cổ điển) | Train của fold | `src/icbhi_train.py:349` |
| Trọng số lớp (cổ điển) | Train của fold (`class_weight`) | `:352, :356, :358` |
| Trung bình, độ lệch chuẩn log-Mel | Phần train sau khi tách validation | `:433` |
| Trọng số lớp (CNN/CRNN) | Phần train | `:441` |
| SpecAugment | Chỉ batch train | `:472` |
| Early stopping | Validation (15% bệnh nhân của train), macro-F1 | `:431, :477` |
| Chọn siêu tham số | Không có: tham số cố định | `:352-359, :533-536` |
| Imputer, chọn đặc trưng, SMOTE | Không áp dụng --- pipeline không dùng | --- |
| Band-pass, resample, cắt/lặp | Không học từ dữ liệu | `:154-166, :201-208` |

- `assert` không trùng ID: định nghĩa `src/icbhi_train.py:227-230`; gọi ở `:241` (official, cho phép 156/218), `:252` (LODO), `:432` (train/validation), và `src/run_official_disjoint.py` (official_disjoint).
- T0: thời điểm chu kỳ thở được chú thích kết thúc. Có tại T0: tín hiệu chu kỳ; thiết bị và vị trí đặt ống nghe (không đưa vào mô hình). Không có tại T0: nhãn, chẩn đoán (chỉ dùng để lọc đối chứng COPD), cột split. Hạn chế: mốc đầu/cuối chu kỳ lấy từ chú thích tay, triển khai thật không có sẵn. (KT2 ghi T0 "Không áp dụng"; nay nêu rõ.)
- Ngưỡng quyết định: không chọn ngưỡng; lấy lớp xác suất/điểm cao nhất (`:361` `clf.predict`, `:452` `argmax`).

### A3. Tái lập từ clone sạch

- Lệnh tái lập: `bash src/run_all.sh <DATA_DIR> runs_repro`
- Môi trường: Python 3.13; `requirements.txt` khóa phiên bản; seed 0. Lần chạy báo cáo: Google Colab, loại GPU và phiên bản torch **không được ghi lại**. Lần chạy lại 27/12/2026: Colab, Tesla T4, Python 3.13.18, torch 2.15.0+cu132, CUDA 13.2.
- Thời gian: cột `secs` của `runs_team06_v2/results.csv` cộng lại 618 s cho 35 lượt huấn luyện + dự đoán (không gồm tải dữ liệu, trích đặc trưng). Lần chạy lại: 630 s cho 40 dòng.
- Kiểm tra đã làm (25/12/2026): clone sạch tại e7d8027 + bản sửa, **dữ liệu giả** (`src/make_synthetic_data.py`), Linux CPU 2 lõi, torch 2.15.0: `run_all.sh` chạy hết, khoảng 137 s. Chỉ chứng minh mã chạy được, **không tái lập số liệu**.
- Mã cũ trên repo dừng với lỗi `unrecognized arguments: --no_specaugment` khi chạy lệnh trong README cũ.

| Chỉ số (ICBHI Score, %) | KT2 B1 | Bài báo hiện tại | Chạy lại (ngày, SHA) | Chênh lệch và lý do |
|---|---|---|---|---|
| Official: LR / SVM / RF | 41,35 / 47,28 / 49,82 | như KT2 | 41,69 / 47,28 / 49,82 (27/12, 6df0d1e) | LR lệch +0,34; SVM, RF trùng |
| Official: CNN / CRNN | 41,14 / 46,63 | như KT2 | 45,32 / 46,49 (27/12, 6df0d1e) | CNN +4,18; CRNN −0,14. Huấn luyện GPU không tất định |
| LODO TB: LR / SVM / RF | 36,6 / 46,4 / 50,4 | như KT2 | 36,5 / 46,4 / 50,4 (27/12, 6df0d1e) | Tái lập được |
| LODO TB: CNN / CRNN | 47,1 / 47,7 | như KT2 | 41,6 / 46,7 (27/12, 6df0d1e) | CNN −5,5; từng fold lệch tới 15,7 |

Đối chiếu (không phải chạy lại): 25/25 dòng bảng KT2 B1 khớp `runs_team06_v2/results.csv` (ICBHI, CI, Se, Sp, macro-F1).

**Chạy lại ngày 27/12/2026** (`bash src/run_all.sh`, seed 0, `results/runs_repro/results.csv`, SHA-256 `90dd75be1c93f40f4b9dbcfb98a6c80a3deb0fbb884c017cd8963ddb0527521c`). Mô hình cổ điển tái lập được (lệch ≤0,34 điểm). Mô hình sâu **không ổn định**: CNN lệch tới 15,7 điểm ở một fold, CRNN tới 3,1 (khi bật SpecAugment) và 10,1 (khi tắt).

**Ablation tiền xử lý chạy lại** (LODO, ICBHI Score trung bình 4 thiết bị, LR / SVM / RF):

| Cấu hình | KT2 B2 | Chạy lại 27/12 | File |
|---|---|---|---|
| Bỏ band-pass | 36,1 / 44,7 / 49,8 | 36,2 / 44,7 / 49,8 | `results/runs_repro_ablation/results.csv` (SHA-256 `6697d8d6…d189`) |
| Peak norm | 34,1 / 43,1 / 46,9 | 34,2 / 43,1 / 47,0 | như trên |
| COPD-only | 27,9 / 44,6 / 46,6 | 27,8 / 44,7 / 46,6 | như trên |
| Đoạn 3,5 s | 35,6 / 46,7 / 49,5 | 35,6 / 46,7 / 49,6 | `results/runs_repro_dur35/results.csv` (SHA-256 `da16b718…98a4`) |

Mọi ô lệch không quá 0,1 điểm. Số 3,5 s trước đây không có file, nay đã truy vết được.

**Ảnh hưởng của hai bệnh nhân chung 156, 218** (bỏ 117 chu kỳ khỏi train, so trong cùng lần chạy):

| Mô hình | Official | Official đã bỏ 156/218 (95% CI) | Chênh |
|---|---|---|---|
| LR | 41,69 | 41,66 (35,58–47,21) | −0,03 |
| SVM | 47,28 | 47,81 (43,66–52,57) | +0,53 |
| RF | 49,82 | 50,01 (47,19–53,57) | +0,20 |
| CNN | 45,32 | 41,63 (34,71–46,74) | −3,69 |
| CRNN | 46,49 | 45,84 (41,05–50,20) | −0,65 |

Mô hình cổ điển thay đổi dưới 1 điểm. Mức giảm của CNN nhỏ hơn độ dao động giữa các lần chạy nên không kết luận được. Không thấy bằng chứng hai bệnh nhân này làm điểm official cao giả.

## B. Review

### B1. Review tự động

- SHA được review: e7d8027c798d4c7602fbb8623d35241ad30e10f0 · Ngày chạy: 25/12/2026
- Lệnh: `python scripts/validate_submission.py submissions/respiratory_sound_team06` → **FAILED** (lỗi cú pháp `submission.json`); `python scripts/review_project.py submissions/respiratory_sound_team06 --milestone final --online`
- Kết quả tại e7d8027: ✅21 ⚠️11 ❌6 👤6 ➖5.
- Chạy lại ngày 27/12/2026 trên Colab tại nhánh gd6 (commit 3db2db7), `--milestone final --online`: ✅32 ⚠️4 ❌3 👤5 ➖5. Ba mục ❌: M3.TRACKING, M4.XAI (lỗi thật, chưa làm) và I.CITATION_INTEGRITY (dương tính giả, xem dòng I.CITATION_INTEGRITY). Sau lần chạy này chỉ còn cập nhật file bài kiểm tra và README.
- Cảnh báo về công cụ: `M4.METRICS` chuyển thành ✅ chỉ vì tài liệu có nhắc "PR-AUC". **PR-AUC vẫn chưa được tính**, nên nhóm giữ 🟡.

| Tiêu chí | Tại e7d8027 | Bản đã sửa | Ghi chú |
|---|---|---|---|
| M0 Cấu trúc bài nộp | 🔴 | 🟡 | topic_slug chưa có trong ngân hàng đề tài |
| M1 Phát biểu bài toán | 🟡 | 🟢 | |
| M1 Y văn / EDA | 🟢 / 🟢 | 🟢 / 🟢 | Công cụ không kiểm Q1/Q2 (xem 0.2 #6) |
| M1 Git & báo cáo tuần | 👤 | 🟡 | thiếu nhánh gd |
| M2 Zero-Leakage / Tiền xử lý / Baseline | 🟡 / 🟡 / 🟢 | 🟢 / 🟢 / 🟢 | |
| M3 Ablation / Regularization / Tracking | 🟡 / 🟡 / 🔴 | 🟢 / 🟡 / 🔴 | |
| M4 Độ đo / XAI / Phân tích lỗi | 🟡 / 🔴 / 🟢 | 🟡 / 🔴 / 🟢 | |
| FINAL Bài báo / Tái lập / Slide | 🔴 / 🟢 / 🔴 | 🟡 / 🟢 / 🟢 | |

### B2. Xử lý phát hiện

"Người xử lý" là đề xuất, nhóm xác nhận. "SHA sửa" điền sau khi commit.

| Mã check | Mức tại e7d8027 | file:dòng | Lỗi thật / dương tính giả | Hành động | Người xử lý | Review lại |
|---|---|---|---|---|---|---|
| S.MANIFEST | ❌ | `submission.json:5` | Thật: thừa dấu `"` | Sửa; SHA cd53a31. Còn ⚠️ vì đề tài tự đề xuất, cần GV duyệt | 20233986 | ⚠️ |
| S.MEMBERS | ❌ | `submission.json` | Thật (hệ quả lỗi trên) | SHA cd53a31 | 20233986 | ✅ |
| M1.GIT | 👤→⚠️ | --- | Thật: chỉ có gd5 | Tạo gd6, gd7; gd1–gd4 không dựng lại giả lịch sử | cả hai | ⚠️ |
| M1.PROBLEM | ⚠️ | `report/bai_kiem_tra/kiem_tra_lan_1.pdf` | Thật với repo: phân tích FP/FN chỉ có ở KT1, chưa nộp lên repo | Thêm KT1; SHA 0be297f | 20233986 | ✅ |
| M2.SPLIT_ASSERT | ⚠️ | `src/icbhi_train.py:227-230` | Thật | Thêm `assert`; SHA 6df0d1e | 20233952 | ✅ |
| M2.PREPROCESS | ⚠️ | bản cũ `src/icbhi_train.py:142, 191` | Dương tính giả: công cụ xếp đề tài là "tabular" nên không tính band-pass dành cho tín hiệu | Không cần sửa; đã có band-pass | 20233952 | ✅ (đổi sau khi đồng bộ mã) |
| M3.ABLATION | ⚠️ | `src/run_ablation.sh` | Thật: chưa commit mã/kết quả ablation | SHA cd53a31 | 20233952 | ✅ |
| M3.REGULARIZATION | ⚠️ | `src/icbhi_train.py:466-485` | Thật: không lưu đường loss/val | Ghi loss, val macro-F1 mỗi epoch và vẽ đường học; trước Final | 20233952 | ⚠️ |
| M3.TRACKING | ❌ | --- | Thật. `results.csv` chỉ lưu kết quả cuối, không lưu quá trình huấn luyện | Thêm TensorBoard/CSV theo epoch; trước Final | 20233952 | ❌ |
| M4.METRICS | ⚠️ | `src/icbhi_train.py:315` | Thật: thiếu PR-AUC. Công cụ coi là nhị phân, thực tế 4 lớp | Thêm `average_precision_score` macro và chạy lại | 20233952 | ✅ giả (xem B1), thực tế vẫn thiếu |
| M4.XAI | ❌ | --- | Thật | Permutation importance/SHAP cho RF, Grad-CAM cho CNN; ≥3 TP, ≥2 FP/FN | 20233986 | ❌ |
| M4.CALIBRATION | ⚠️ | `src/icbhi_train.py:298` | Thật với mã cũ (không tính calibration). Còn thiếu **đường** calibration dù công cụ đã đạt | Đồng bộ mã; vẽ đường calibration | 20233952 | ✅ |
| F.PAPER_STRUCTURE | ⚠️ | `report/paper.pdf` | Dương tính giả: bài có "III. Results and Discussion", "V. Conclusion", "References"; công cụ không đọc được tiêu đề trong PDF hai cột | Không sửa | 20233986 | ⚠️ |
| F.AI_DISCLOSURE | ❌ | `docs/ai_disclosure_log.md` | Thật | Thêm mục khai báo trong bài báo và nhật ký; SHA d188a04 | 20233986 | ✅ |
| F.CREDIT | ⚠️ | `README.md` (Contributions) | Thật | Thêm bảng CRediT; SHA d188a04 | 20233986 | ✅ |
| F.SLIDES | ❌ | `slides/` | Thật: thư mục trống | Thêm slide đã bỏ họ tên; SHA d188a04 | 20233986 | ✅ |
| I.CITATION_INTEGRITY | ❌ | `report/` | Dương tính giả: công cụ chỉ tra api.crossref.org, còn DOI arXiv (10.48550) và IEEE DataPort (10.21227) không đăng ký ở Crossref. Claude tra 27/12: 8 bài arXiv và bộ SPRSound đều tồn tại | Giữ trích dẫn, giải thích; thêm `references.bib` (chưa làm) | 20233986 | ❌ |
| I.RESULT_TRACE | ⚠️ | `results/` | Thật: không commit file kết quả | Commit 2 `results.csv` (309/363 số trong bảng khớp tự động) | 20233952 | ✅ |

### B3. Review nội bộ qua PR

Hai PR, người review (20233952) khác tác giả (20233986). PR #1 được review sau khi merge.

| PR (link) | Tác giả | Reviewer | Nội dung review chính | Commit sửa | Bài học |
|---|---|---|---|---|---|
| [#1](https://github.com/MountTung/hmyt-project/pull/1) gd6 → gd5 | 20233986 | 20233952 | Tag kết quả thiếu `--dur` nên có thể bỏ qua nhầm lượt 3,5 s | d7f531f | Mọi tham số làm đổi kết quả phải nằm trong tag |
| [#2](https://github.com/MountTung/hmyt-project/pull/2) gd7 → gd6 | 20233986 | 20233952 | Bảng B3 ghi ngược tác giả và reviewer, còn ghi chưa có PR | 3b8a932 | Đối chiếu bài viết với lịch sử PR thật |

### B4. Biomedical Reproducibility Checklist

| Mục | Đạt / Chưa | Bằng chứng | Kế hoạch nếu Chưa |
|---|---|---|---|
| Dữ liệu được phép dùng; nguồn, phiên bản, link; không định danh | **Chưa** | Nguồn, phiên bản, ID số: README. Giấy phép: Kaggle API trả `unknown` | Đọc điều khoản trên trang challenge, hỏi GV |
| Chia theo bệnh nhân + assert | Đạt (official split chung 156, 218; đã đo ảnh hưởng) | `src/icbhi_train.py:227-253, 432`; A3 | |
| Scaler/Imputer/chọn đặc trưng/SMOTE chỉ fit trên Train | Đạt | `:349, :433` | |
| Cố định random seed | Đạt (GPU không tất định) | `:426-427, :431` | 3 seed |
| requirements.txt cố định phiên bản; README có lệnh tái lập | Đạt | `requirements.txt`, `src/run_all.sh`; chạy lại 27/12 trên Colab, torch 2.15.0+cu132 | |
| Sens, Spec, F1, ROC-AUC, PR-AUC + 95% CI | **Chưa** | Có Se, Sp, F1, AUC; CI chỉ cho ICBHI Score | Thêm PR-AUC, CI cho Se/AUC |
| XAI + phân tích lỗi | **Chưa** (XAI) | Phân tích lỗi: recall từng lớp (`results.csv`) | XAI trước Final |
| Số liệu truy vết được tới output | Đạt một phần | 5 file `results.csv`, gồm cả 3,5 s | Đối chiếu nốt số trong bài báo; công cụ tự động chưa khớp hết |
| Trích dẫn có trong .bib, DOI đã xác minh | **Chưa** | Không có `.bib` | Xuất từ Mendeley |
| AI Disclosure + docs/ai_disclosure_log.md | Đạt | `report/paper.pdf`, `docs/ai_disclosure_log.md` | |

### B5. Review lại y văn

- Bài thêm / bỏ giữa KT1 và KT2: Không áp dụng --- bản KT1 đã nộp (`kiem_tra_lan_1.pdf`) chỉ nêu thông tin và quy tắc ma trận, không liệt kê bài báo nào để so. KT2 A2 có 11 mục (R1–R11); theo cách trích dẫn trong KT2 chỉ R1 và R9 là tạp chí (chưa kiểm hạng Q), R11 là bộ dữ liệu, còn lại là arXiv/hội nghị.
- Cách chọn ngẫu nhiên: danh sách 10 số (mỗi mục R1–R8, R10, R11 một số), Python `random.seed(176060); random.sample(pool, 3)` → R8, R3, R6.
- Việc đối chiếu do Claude thực hiện trên bản arXiv ngày 25/12/2026; 20233986 xác nhận đã tự đọc PDF và đối chiếu số liệu.

| # bài | Số liệu trong ma trận | Vị trí trong PDF gốc | Khớp? |
|---|---|---|---|
| R8 | +9,84% F-score | arXiv:2104.14921: Abstract, Section V; Table II (0,7487 → 0,8471) | Khớp (mức tăng tuyệt đối, bài toán crackle nhị phân) |
| R3 | ICBHI Score 62,37 | arXiv:2305.14032: Table 3 (và Table 2); Se 43,07, Sp 81,66 | Khớp |
| R6 | 63,54 (−0,88 khi không metadata) | arXiv:2406.06786: Table 3, 5, 6 | 63,54 khớp; phần **−0,88 sai** (0.2 #7) |

- Kết quả kiểm DOI (`--online`, 27/12): công cụ báo 8 DOI không có trên Crossref và 1 DOI lỗi mạng. Nguyên nhân: DOI arXiv và IEEE DataPort không thuộc Crossref. Claude tra lại 27/12: arXiv 2011.00196, 2305.14032, 2311.09655, 2312.09603, 2406.06786, 2501.00064, 2104.14921, 2605.29862 và 10.21227/nfkk-1x47 đều tồn tại.
- So sánh với y văn bằng kết quả cuối (official split):

| Bài | Kết quả của họ | Kết quả tốt nhất của nhóm | Điểm không công bằng |
|---|---|---|---|
| R6 BTS | 63,54 | RF 49,82 (CI 46,69–53,27) | Backbone tiền huấn luyện + metadata; nhóm huấn luyện từ đầu |
| R5 SG-SCL | 61,71 | như trên | AST tiền huấn luyện, dùng nhãn thiết bị trong loss |
| R10 Koo et al. | OOD TB 56,50 | LODO TB cao nhất RF 50,41 (chủ yếu đoán Normal); CRNN 47,70 | Federated, thêm SPRSound, gộp Littmann, loại bệnh nhân nhiều thiết bị |

Thêm: nhóm 1 seed, họ lấy trung bình nhiều lần chạy; "tốt nhất" của nhóm được chọn sau khi xem tập test nên lạc quan.

## C. Quản lý dự án

### C1. Kế hoạch so với thực tế

KT2 B4 chỉ ghi mốc (M2, M3, M4, Final), không ghi ngày dự kiến. Cột "Ngày xong" là ngày file **được commit**, có thể muộn hơn ngày làm xong. Trễ do đổi mô hình từ 88 đặc trưng đa miền sang CNN/CRNN (nhóm khai).

| Việc | Phụ trách | Mốc | Ngày dự kiến (KT2) | Ngày xong | Bằng chứng | Lệch + lý do |
|---|---|---|---|---|---|---|
| Part I–II (bài toán, y văn, gap) | 20233986 | M2 | "done" | 16/11 (bản nháp), 12/12 (bản điền đủ) | 17b6959, 286139f | Bản 16/11 còn nhiều "ĐIỀN" |
| EDA | 20233986 | M2 | "done" | 12/12 | f8921a0 | Trễ do đổi mô hình từ 88 đặc trưng đa miền sang CNN/CRNN (nhóm khai) |
| Baseline cổ điển + official | 20233952 | M2 | "done" | số liệu 12/12 | 286139f | Colab mất `/content`, phải chạy lại (KT2 B1) |
| CNN/CRNN + LODO + official | 20233952 | M3 (tuần 10) | "done" | số liệu 12/12 | 286139f | Trễ do đổi mô hình từ 88 đặc trưng đa miền sang CNN/CRNN (nhóm khai) |
| Ablation | 20233952 | M3 | "done" | số liệu 12/12; mã lên repo: bài này | 286139f, cd53a31 | Lỗi bỏ qua lượt chạy khi đổi `--dur`; chạy lại |
| AUC, Brier, slope, ablation SpecAugment | 20233952 | M4 (tuần 12) | "done" | số liệu 12/12 | 286139f | Đường calibration, nhiều seed: chưa |
| Báo cáo cuối + datasheet + checklist | 20233986 | Final (tuần 15) | "ĐIỀN" | phụ lục 15/12; chưa xong toàn bộ | c3ed870 | Trễ do đổi mô hình từ 88 đặc trưng đa miền sang CNN/CRNN (nhóm khai) |
| (Phát sinh) Bài báo IEEE | 20233986 | Final | --- | 12/12; bản bổ sung: bài này | 899b3b3 | |
| (Phát sinh) Đồng bộ mã, `assert`, bỏ họ tên | cả hai | --- | --- | 27/12 | cd53a31, 6df0d1e, d188a04; PR #1, #2 | Phát hiện 25/12 |
| (Phát sinh) XAI, tracking, PR-AUC | 20233986 | M4 | --- | chưa | --- | Quá mốc M4 |

### C2. Kỷ luật Git

| Nhánh | Có? | SHA cuối |
|---|---|---|
| gd1-proposal | Không (nhóm bắt đầu làm trên GitHub từ KT2) | --- |
| gd2-dataset-eda | Không | --- |
| gd3-preprocessing | Không | --- |
| gd4-baseline-model | Không | --- |
| gd5-proposed-model | Có | e7d8027c798d4c7602fbb8623d35241ad30e10f0 |
| gd6-evaluation-xai | Có (tạo 27/12) | SHA nộp ghi trong comment xác nhận |
| gd7-ieee-paper | Có (tạo 27/12) | 47afacc |

- Issue báo cáo tuần trên GitHub: nhóm không lập. Nhóm báo cáo tuần trực tiếp với giảng viên 2 lần (nhóm tự khai, repo không có bản ghi).
- Commit đúng quy ước: **0/38 (0%)** commit của thư mục nhóm tại e7d8027. Lệnh: `git log e7d8027 --format=%s -- submissions/respiratory_sound_team06 | grep -cE '^(feat|fix|docs|refactor|test|chore|build|ci|style|perf)(\([^)]*\))?!?: '` (0) và `... | wc -l` (38). Phần lớn là "Add files via upload" từ web.
- Commit theo thành viên (`git shortlog -sn e7d8027`, bỏ commit của repo mẫu): 40 commit toàn nhánh từ **một tài khoản** (alias A, 38 trong thư mục nhóm). Thành viên còn lại: 0 commit. Tài khoản A là 20233986.

### C3. Vai trò và đóng góp

| Vai trò CRediT (khung lớp) | MSSV | Sản phẩm chính | Bằng chứng | Khác KT1? |
|---|---|---|---|---|
| Project Lead & ML Architect | 20233986 | Chọn mô hình, giao thức | | KT1 không có bảng đóng góp |
| Data & Preprocess Specialist | 20233986 | EDA, tiền xử lý | `src/icbhi_deep_eda.py` | |
| Evaluation & XAI Specialist | 20233986 | Metric, ablation, XAI (chưa có) | `results/` | |
| Documentation & MLOps Engineer | 20233986 (đề xuất) | Báo cáo, y văn, README | KT2 header | |

Vai trò đã khai ở KT2: 20233986 --- y văn, gap, báo cáo; 20233952 --- huấn luyện. Lịch sử Git không chứng minh được đóng góp của thành viên thứ hai.

### C4. Rủi ro và nhật ký quyết định

| Rủi ro (KT2 B5) | Điều đã xảy ra | Cách xử lý | Bằng chứng |
|---|---|---|---|
| 1. Thiết bị lẫn với chẩn đoán | Xác nhận: AKG, Litt3200 toàn COPD | Chạy COPD-only; cặp AKG↔Litt3200 chưa chạy | tag `copd=1` |
| 2. Dữ liệu nhỏ, CI rộng | Xảy ra (SVM Litt3200: 43,88–59,17; 11 bệnh nhân test) | Báo CI, không kết luận từ fold nhỏ | `results.csv` |
| 3. Split chính thức, số liệu theo thiết bị trong y văn lệch nhau | Lấy được split, chạy official; 11 chu kỳ train không khớp | Loại 11 chu kỳ khỏi official | KT2 B1 |
| 4. Điểm quanh 50 | Xảy ra: không mô hình nào vượt mốc 50 rõ ràng ở official split hay ở trung bình LODO (ngoại lệ một fold: CRNN trên LittC2SE 66,5; CI 57,9–72,0) | Luôn báo mốc hằng số và Se/Sp | KT2 B1 |
| 5. Chưa có xác suất/calibration | Đã bổ sung; calibration kém (slope official 0,04–0,52) | Ghi rõ không đọc xác suất như nguy cơ | cột `calib_slope_abnormal` |

| Ngày (bằng chứng) | Quyết định | Phương án đã cân nhắc | Lý do chọn | Bằng chứng |
|---|---|---|---|---|
| 16/11 (KT2) | Đánh giá bằng LODO, giữ official để so y văn | Chỉ official; gộp Littmann | Gap G1 là thiết bị chưa thấy; bỏ bệnh nhân trùng khỏi train | `src/icbhi_train.py:244-253` |
| 12/12 (commit số liệu) | Giữ `norm=none`, band-pass, 5 s | peak norm; bỏ band-pass; 3,5 s | Không biến thể nào tốt hơn rõ (chênh ≤3,5 điểm). Lưu ý: so trên fold test, không có vòng chọn riêng | KT2 B2 |
| 12/12 | Báo cáo lượt chạy `runs_team06_v2` | lượt đầu `runs_team06` | Là lượt duy nhất có AUC, Brier, calibration | KT2 B1 |
| 12/12 (KT2) | Loại toàn bộ dữ liệu do một công cụ AI khác bịa ra | giữ lại | Không truy được về output thật | KT2 D |

- Rủi ro còn lại đến Final: chưa có XAI và tracking; 1 seed; giấy phép dữ liệu chưa rõ; review mới bắt đầu từ 27/12 (PR #1 review sau khi merge); mã và tài liệu vẫn do một tài khoản commit; họ tên còn trong lịch sử Git.

## D. Quản lý dữ liệu nghiên cứu

### D1. Vòng đời dữ liệu

| Giai đoạn / lớp ngang | Nhóm đã làm gì | Bằng chứng | Khoảng trống |
|---|---|---|---|
| 1. Lập kế hoạch / DMP | Không có DMP từ đầu; viết ở bài này | D2 | Thiếu quy tắc phiên bản mã/kết quả (gây lỗi D5) |
| 2. Thu thập | Không thu mới; tải Kaggle v2 ngày 11/10/2026 + split chính thức | KT2 C1, checksum | Giấy phép chưa rõ |
| 3. Xử lý và làm sạch | Đọc chú thích, band-pass, cắt chu kỳ; bỏ recording thiếu wav | `src/icbhi_train.py:90-219` | Chưa lưu log số mẫu bị bỏ |
| 4. Chuẩn hóa | Quy ước tên file ICBHI, nhãn 4 lớp, sr 4 kHz | `:116, :533` | Không dùng chuẩn y tế liên thông |
| 5. Phân tích và tái lập | 5 mô hình, CI, `run_all.sh` | `results/` | 1 seed; đã chạy lại 27/12, mô hình sâu dao động lớn |
| 6. FAIR và chia sẻ | Mã, kết quả tổng hợp công khai trên GitHub | fork | Chưa có DOI, LICENSE, release |
| 7. Lưu trữ và hủy an toàn | Chưa có chính sách trước bài này | D2.4 | Cache từng mất khi đổi Colab runtime |
| Lớp ngang: quản trị | Nhóm 2 người, chưa có quy trình duyệt | --- | PR + review |
| Lớp ngang: bảo mật, riêng tư | Chỉ ID số; không commit audio | README | Token API phải để trong Colab Secrets |
| Lớp ngang: pháp lý, đạo đức | Dùng dữ liệu công khai cho học tập | KT2 C1 | Giấy phép `unknown`; chưa dẫn phê duyệt đạo đức của bộ gốc |
| Lớp ngang: Data Steward | Chưa chỉ định trước đây | D2.6 | 20233986 |

### D2. DMP rút gọn

**1. Loại dữ liệu.**

| Dữ liệu | Loại | Định dạng | Quy mô |
|---|---|---|---|
| Âm phổi ICBHI | Thô | `.wav` 4–44,1 kHz | 920 bản ghi, 126 bệnh nhân, khoảng 5,5 giờ; dung lượng zip 3,7 GB (giải nén 4,1 GB; đo trên Colab 27/12) |
| Chú thích chu kỳ, chẩn đoán, split | Thô (metadata) | `.txt` | 6.898 chu kỳ |
| Đặc trưng | Dẫn xuất | `.npz`: log-Mel 6.898×64×157 (float16), vector 6.898×90 (float32) | khoảng 141 MB (tính từ kích thước mảng, chưa nén) |
| Trọng số mô hình | Dẫn xuất | Không lưu (`icbhi_train.py` không gọi `torch.save`) | --- |
| Kết quả | Dẫn xuất | `.csv` tổng hợp theo mô hình/fold | 5 file (2 lượt gốc, 3 file chạy lại) |

**2. Công cụ, mã nguồn.** Python 3.13 (kiểm thử), numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.10.0, librosa 1.0.1, soundfile 0.14.0, matplotlib 3.11.2, torch (Colab, phiên bản không ghi). Mã ở `src/`, quản lý bằng Git.

**3. Chuẩn dữ liệu.** Cấu trúc theo tên file ICBHI `patient_rec_location_mode_device` và chú thích `start end crackle wheeze`. Không dùng WFDB, DICOM, FHIR, SNOMED CT: bộ dữ liệu phát hành dạng wav/txt và đề tài không tích hợp hệ thống bệnh viện. Hệ quả: nhãn và thiết bị không liên thông máy-đọc với EHR.

**4. Bảo tồn.**
- Thô: không đưa lên repo; lấy lại từ Kaggle/trang challenge và kiểm SHA-256 (archive `631ff3c4a6afb3fbe2e00f7f94bfe7ec549f519a32006c83509424b99d150005`). Không lưu bản sao dữ liệu thô trên Drive; Drive chỉ lưu các file kết quả.
- Đặc trưng: tái sinh được từ mã; không chia sẻ.
- Mã và kết quả: công khai trên GitHub; gắn release khi nộp Final; chưa có DOI.
- Sau học phần (**đề xuất, nhóm xác nhận**): xóa bản sao audio và cache trên Colab và máy cá nhân (nếu còn) trong 30 ngày sau khi có điểm; giữ mã, `results.csv`, checksum. Người làm: Data Steward.

**5. Truy cập, tái sử dụng, riêng tư.**
- Căn cứ sử dụng: bộ dữ liệu công bố cho nghiên cứu (R1); bản Kaggle không nêu giấy phép (`unknown`) nên nhóm không phân phối lại audio/đặc trưng. Không có DUA ký riêng.
- Khử định danh: tên file chỉ có ID số.
- Rủi ro tái định danh đặc thù âm thanh: bản ghi có thể lẫn **giọng nói** của bệnh nhân hoặc người xung quanh; metadata tuổi, giới, BMI kết hợp bệnh hiếm có thể thu hẹp danh tính. Nhóm chưa nghe rà soát bản ghi.
- Biện pháp: không commit audio; không đưa audio vào công cụ AI trực tuyến (nhóm xác nhận chưa gửi file âm thanh nào); không dùng tuổi/giới làm đầu vào; chỉ công bố số tổng hợp.

**6. Giám sát.** Data Steward: 20233986. Đề xuất mỗi PR kiểm: (a) SHA-256 của `results.csv` khớp README; (b) không có wav, npz, token, họ tên; (c) `validate_submission.py` PASSED. Chưa có issue báo cáo tuần để ghi.

### D3. Protocol -- DMP -- CRF và từ điển dữ liệu

| Vai trò | Tài liệu của nhóm |
|---|---|
| Protocol | `report/bai_kiem_tra/kiem_tra_lan_1.pdf` (bài toán, metric, chia tập) và `kiem_tra_lan_2.md` (gap, giao thức) |
| DMP | Mục D2 của file này |
| CRF / bảng biến | Bảng dưới (dữ liệu thứ cấp nên không có phiếu thu riêng) |

| Tên biến | Định nghĩa | Kiểu | Đơn vị | Miền giá trị / mã hóa | Có tại T0? | Nguồn | % thiếu |
|---|---|---|---|---|---|---|---|
| patient_id | Mã bệnh nhân | chuỗi số | --- | 126 giá trị | Có | trường 1 tên file | 0 (bắt buộc bởi mẫu tên) |
| stem | Mã bản ghi | chuỗi | --- | 920 giá trị | Có | tên file | 0 |
| location | Vị trí nghe | phân loại | --- | Tc, Al, Ar, Pl, Pr, Ll, Lr | Có | trường 3 | 0 |
| mode | Chế độ thu (không dùng) | phân loại | --- | sc, mc | Có | trường 4 | 0 |
| device | Ống nghe | phân loại | --- | AKGC417L, Meditron, LittC2SE, Litt3200 | Có | trường 5 | 0 (dừng nếu giá trị lạ) |
| start, end | Mốc đầu, cuối chu kỳ | số thực | giây | độ dài 0,26–16,2 (slide EDA) | Có (từ chú thích tay) | cột 1, 2 file txt | 0 |
| crackle, wheeze | Có tiếng ran nổ / rít | nhị phân | --- | 0, 1 | Không | cột 3, 4 | 0 |
| label, y | Nhãn 4 lớp | phân loại | --- | Normal=0, Crackle=1, Wheeze=2, Both=3 | Không (kết cục) | dẫn xuất, `:116` | 0 |
| diagnosis | Chẩn đoán cấp bệnh nhân (lọc COPD) | phân loại | --- | COPD, Healthy, ... | Không | `ICBHI_Challenge_diagnosis.txt` | 0% (0/126 bệnh nhân) |
| split | Phần của official split | phân loại | --- | train, test | Không | `ICBHI_challenge_train_test.txt` | 11/6.898 chu kỳ (0,16%) |
| âm thanh chu kỳ | Đầu vào mô hình | chuỗi số | biên độ chuẩn hóa | 4 kHz, 20.000 mẫu | Có | wav | 0 |

Tuổi, giới, BMI có trong bộ gốc nhưng không dùng để chia tập, gán nhãn hay lọc.

### D4. Truy vết nguồn gốc

```mermaid
flowchart TD
  A["920 bản ghi / 126 BN / 6.898 chu kỳ<br/>N 3642, C 1864, W 886, B 506"]
  A --> O["Official: khớp split<br/>train 4.131 + test 2.756<br/>(11 chu kỳ không khớp bị bỏ)"]
  O --> OX["Train và test chung BN 156, 218"]
  A --> L1["Test AKG 4.346 (32 BN)<br/>train 2.541, bỏ 11"]
  A --> L2["Test Litt3200 502 (11 BN)<br/>train 6.281, bỏ 115"]
  A --> L3["Test LittC2SE 594 (23 BN)<br/>train 6.078, bỏ 226"]
  A --> L4["Test Meditron 1.456 (64 BN)<br/>train 5.382, bỏ 60"]
  A --> K["COPD-only (64 BN): test AKG 4.346,<br/>Litt3200 502, LittC2SE 323, Meditron 575"]
```

- Kiểm tra cộng: mỗi fold LODO có train + test + bỏ = 6.898. Tổng BN test 4 fold là 130 vì 4 bệnh nhân (112, 158, 218, 226) dùng 2 thiết bị.
- Khớp KT1 (126 BN, 920, 6.898, phân bố lớp) và KT2. Khác duy nhất: official dùng 6.887/6.898.
- Phiên bản + checksum: Kaggle v2, giống KT2 C1; không đổi.

| Quyết định làm sạch | Số mẫu bị ảnh hưởng | file:dòng | Lý do |
|---|---|---|---|
| Bỏ recording có chú thích nhưng thiếu wav | 0 (đủ 6.898 chu kỳ) | `src/icbhi_train.py:131-135` | Không có tín hiệu |
| Gộp crackle+wheeze thành "Both" | 506 | `:116` | 4 lớp theo challenge |
| Bỏ chu kỳ không khớp split (chỉ official) | 11 | `:237-243` | Không biết thuộc phần nào |
| Bỏ chu kỳ train của BN có trong test (LODO) | 11 / 115 / 226 / 60 | `:250-251` | Chống leakage |
| Lọc COPD (đối chứng) | 6.898 → 5.746 | `:557-560` | Tách ảnh hưởng chẩn đoán |
| Trừ trung bình (bỏ DC) | mọi chu kỳ | `:206` | Lệch nền |
| Cắt/lặp về 5,0 s | mọi chu kỳ; 234/6.898 chu kỳ dài hơn 5 s bị cắt (đếm từ file chú thích, 27/12) | `:161-166` | Đầu vào cố định |

### D5. Lỗi thượng nguồn

- Lỗi: mã trên repo là phiên bản cũ, không phải bản đã sinh số liệu của KT2 và bài báo; file kết quả cũng không được commit.
- Phát hiện ở đâu, khi nào: review cho bài kiểm tra 3, 25/12/2026 (`unrecognized arguments: --no_specaugment`; công cụ báo không có output để đối chiếu).
- Gốc ở giai đoạn: 1 (lập kế hoạch) --- không quy định phiên bản mã, kết quả; tải file lên bằng web thay vì commit từ môi trường chạy.
- Chi phí sửa: đồng bộ 3 file mã, 2 file kết quả, README; không số liệu nào đổi. Giờ công: không ghi lại; commit đồng bộ: cd53a31. Nếu mất bản mã đúng thì toàn bộ 35 dòng kết quả không tái lập được.
- Mục DMP lẽ ra đã chặn: D2.4 (mã và kết quả cùng commit) và D2.6 (kiểm SHA-256 `results.csv` ở mỗi PR).

## E. Tổng hợp và tự thẩm định

### E1. Chuỗi lập luận

| Câu hỏi (KT1) | Gap | Phương pháp | Kết quả (Se là metric chính của KT1; ICBHI kèm 95% CI) | Hạn chế |
|---|---|---|---|---|
| Phát hiện tiếng phổi bất thường để sàng lọc, không bỏ sót | Giao thức không so được | Official split, 5 mô hình | Se cao nhất: CRNN 51,2 (ICBHI 46,6; CI 40,9–52,3). ICBHI cao nhất: RF 49,8 (CI 46,7–53,3) nhưng Se 19,0 | Chung 2 bệnh nhân |
| Như trên, với thiết bị lạ | Thiết bị chưa thấy | LODO 4 fold | TB: Se CRNN 51,0, CNN 41,5, LR 34,9, SVM 25,7, RF 9,3; ICBHI 36,6–50,4 | Thiết bị lẫn quần thể |
| Lớp thiểu số | Wheeze, Both yếu | Trọng số lớp | CRNN official: recall Wheeze 34,0; Both 25,2 | Chưa giải quyết |

**95% CI của Se không có** (mã chỉ bootstrap ICBHI Score, `src/icbhi_train.py:268`).

- Kết quả có trả lời câu hỏi lâm sàng ở KT1 không: **Không.** Mô hình bỏ sót (hoặc phân sai lớp) khoảng một nửa số chu kỳ bất thường ngay ở mức tốt nhất, và ICBHI Score ở official split và trung bình LODO không vượt mốc hằng số 50 một cách rõ ràng. Không dùng được làm công cụ sàng lọc. Kết quả chỉ cho thấy điểm số phụ thuộc mạnh vào thiết bị/đoàn hệ bị giữ ra.

### E2. PROBAST+AI lần 2

| Miền | Nguy cơ ở KT2 | Hiện nay | Lý do | Bằng chứng |
|---|---|---|---|---|
| Người tham gia và nguồn dữ liệu | Cao | Cao | Một bộ dữ liệu, thiết bị lẫn chẩn đoán; không đổi | tag `copd=1` |
| Biến dự báo | Chưa rõ | Chưa rõ | Mốc chu kỳ do người chú thích | `src/icbhi_train.py:201-208` |
| Kết cục | Chưa rõ | Chưa rõ | Chưa đánh giá độ tin cậy người gán nhãn | chú thích ICBHI |
| Phân tích | Cao | Cao | Đã thêm `assert` và đưa kết quả lên repo, nhưng 1 seed, không tinh chỉnh, chọn cấu hình trên test, calibration kém | `:227-230`; `results/` |

### E3. Ba điểm yếu lớn nhất

| # | Điểm yếu | Bằng chứng | Ảnh hưởng tới kết luận | Sửa trước Final? |
|---|---|---|---|---|
| 1 | Hiệu năng không đạt yêu cầu sàng lọc; calibration kém | Se official ≤51,2, Se trung bình LODO ≤51,0; slope official 0,04–0,52 | Không được khuyến nghị sử dụng lâm sàng | Không sửa hết được; thử backbone tiền huấn luyện |
| 2 | Thiết bị lẫn với quần thể; official chung 156/218 | AKG, Litt3200 toàn COPD | LODO không quy được cho riêng thiết bị | Đo được ảnh hưởng 156/218 (chạy `official_disjoint`); lẫn chẩn đoán thì không |
| 3 | Một seed, huấn luyện GPU không ổn định, chọn cấu hình khi đã xem test | CNN lệch tới 15,7 điểm giữa hai lần chạy cùng seed (A3) | Thứ hạng giữa các mô hình sâu và ablation của chúng không kết luận được | Có: chạy 3 seed |

## F. Khai báo dùng AI

| Công cụ | Dùng cho phần nào | Nhóm đã kiểm chứng lại bằng cách nào |
|---|---|---|
| Claude (Anthropic) | Soạn bản nháp toàn bộ bài KT3; chạy công cụ review; `assert`, `run_all.sh`; bỏ họ tên; đối chiếu 3 số y văn | 20233986 đã đọc lại bài, chạy lại thí nghiệm trên Colab ngày 27/12, tự đọc PDF các bài báo và đối chiếu số liệu |
| Claude | Trước đó: y văn (KT2), mã đánh giá, slide, phụ lục, bài báo | Xem `docs/ai_disclosure_log.md` |
| Gemini | Một lần sinh dữ liệu bịa (khai ở KT2 D) | Nhóm phát hiện và loại toàn bộ |

## Điểm thưởng: maDMP

`bai_kiem_tra/dmp.json` theo RDA DMP Common Standard, khớp mục D2. Địa chỉ liên hệ đang để giữ chỗ (`data-steward@example.org`); nhóm giữ địa chỉ giữ chỗ vì không có email nhóm và email cá nhân chứa tên (cố ý, không phải địa chỉ nhận thư được).

Lệnh kiểm tra (schema `examples/JSON/JSON-schema/1.2/maDMP-schema-1.2.json`, repo RDA-DMP-Common/RDA-DMP-Common-Standard, commit 76452a5442d6205853132addf4767b5355d2fba0; `jsonschema` 4.26.0), chạy 26/12/2026: 0 lỗi.

```
python -c "import json,jsonschema; jsonschema.validate(json.load(open('dmp.json',encoding='utf-8')), json.load(open('maDMP-schema-1.2.json',encoding='utf-8')))"
```
