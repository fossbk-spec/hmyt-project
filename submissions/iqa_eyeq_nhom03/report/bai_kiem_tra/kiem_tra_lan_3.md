# Bài kiểm tra lần 3 — nhom03 — iqa_fundus

- Fork: https://github.com/kmyquachnguyen219-source/hmyt-project · Nhánh: `submit/iqa_eyeq-nhom03`. Hai nhánh `gd6-evaluation-xai` và `gd7-ieee-paper` được tạo sáng 28/12. Xem C2 và B3.
- Thư mục nộp: `submissions/iqa_eyeq_nhom03/report/bai_kiem_tra/`. Tên thư mục chưa khớp quy ước `iqa_fundus_nhom03`. Xem B2, check `S.MANIFEST`.
- Thành viên (MSSV) và vai trò theo KT2: 20233761 (Project Lead / ML), 20233768 (Data & Preprocess), 20233774 (Eval & XAI / Docs & MLOps). Vai trò thực tế ghi ở C3.
- SHA nộp KT2: `1302f3ca7cefcf7f886bf1dd7798a007e076d831` (fork `huyismyname/hmyt-project`, nhánh `gd5-proposed-model`, file `submissions/N03_iqa_eyeq/report/kiem_tra_lan_2.md`) · Link KT1 trên Drive: xem dòng KT1 trong `README.md` cùng thư mục
- Mốc thời gian: số liệu repo lấy tại SHA `e75178728fef77d1acdceaa97d7c80b1eb4d921c` (20/12/2026 21:48), là head nhánh nộp trước KT3. File này được viết ngày 28/12/2026.

> **Quy ước.** Chỗ nào nhóm không có bằng chứng thì ghi rõ "chưa có" hoặc "chưa làm". Notebook trích dạng `file [cell i, dòng j]`, trong đó *i* là chỉ số tuyệt đối của ô trong `.ipynb` (đếm từ 0, gồm cả ô markdown) và *j* đếm từ 1. Báo cáo của `review_project.py` đếm ô từ 1, nên số ô của công cụ lớn hơn số ô ở đây 1 đơn vị. Thời gian trên Drive là UTC.

---

## 0. Nối Bài kiểm tra 1 và 2

### 0.1. Truy vết cam kết

| Cam kết | Nguồn (KT1 mục… / KT2 mục…) | Nội dung đã cam kết | Hiện trạng | Bằng chứng |
|---|---|---|---|---|
| Bài toán (quần thể, X, Y) | KT1 Phần I; KT2 C2 | Quần thể: ảnh màu đáy mắt chụp sàng lọc võng mạc đái tháo đường (EyePACS). X: ảnh RGB. Y: chất lượng 3 lớp Good/Usable/Reject. Loại bài toán: phân loại đa lớp, dùng làm cổng kiểm soát trước mô hình chẩn đoán | **Giữ nguyên** | `report/N03_Fundus_IQA_IEEE.tex:73–143`; nhãn `quality` 0/1/2 ở `eyeq_labels.csv` (xem D3) |
| Metric chính + lý do FP/FN | KT1 Phần I; KT2 A3-G4, B1 | Ca nguy hiểm nhất là ảnh Reject bị cho qua cổng: mô hình chẩn đoán đọc một ảnh không đọc được và có thể bỏ sót bệnh. Ca ngược lại (chặn nhầm ảnh Usable) chỉ tốn một lần chụp lại. Metric chính: **độ nhạy Reject** và **số ảnh Reject lọt cổng (leak)**. Macro-F1 là metric phụ | **Giữ nguyên, có bổ sung.** Đã thêm "Usable bị chặn" làm chỉ số chi phí đi kèm. KT1 coi cả Usable lẫn Reject lọt thành Good là nguy hiểm; từ KT2 thu hẹp về Reject. 95% CI theo bệnh nhân và PR-AUC được bổ sung ở KT3 (E8) | `src/03_Code/e1_results.json` (`per_class.Reject.sensitivity` = 0.6733); `e8_results.json`; `e7_summary.csv`; `e7_paired_bootstrap.csv` |
| Gap G1: rò rỉ dữ liệu, kết quả thổi phồng | KT1 II.2 / KT2 A3 | Chia theo bệnh nhân, có assert | **Đã giải quyết** | `Milestone3_E1_FGRNet_Reproduce.ipynb [cell 4, dòng 41–43]`; output `[ZERO-LEAKAGE CHECK] … PASS` ở `Milestone3_E6_…ipynb` và `Milestone3_E7_…ipynb [cell 4]` |
| Gap G2: thiếu hiệu chỉnh và cơ chế từ chối | KT2 A3 | Temperature scaling + reject option | **Đã giải quyết** (E2, E3) | `e2_results.json`: T = 0.831, ECE 0.0297 → 0.0114; `e3_results.json`: coverage 0.862 cho accuracy 0.890 |
| Gap G3: thiếu kiểm chứng ngoại vi | KT2 A3 | Kiểm chứng trên DRIMDB | **Đã chạy, kết quả âm tính.** AUC 0.663 [0.623–0.703], ECE 0.266. Thành phần gói DRIMDB trên Kaggle vẫn chưa được kiểm tra (651 ảnh so với khoảng 216 ảnh của bản gốc) | `e4_results.json`; `report/…tex:513–527` |
| Gap G4: bỏ qua lỗi Reject lọt cổng | KT2 A3 | Lấy leak làm metric chính và giảm nó | **Đã giải quyết một phần.** E5a: leak 1,052 → 699 (−34%), độ nhạy Reject 0.673 → 0.783. Đánh đổi: số ảnh Usable bị chặn tăng 268 → 570 | `e5a_tau037_val_selected.json`; `report/…tex:407–437` |
| Gap (KT1 II.2) | KT1 II.2 | KT1 Câu 2.2 nêu 3 gap: nghi rò rỉ dữ liệu, thiếu external validation, thiếu calibration/CI. Cả 3 được KT2 giữ lại thành G1, G3, G2 | **Đã xử lý cả 3** (xem các dòng G1–G3) | `kiem_tra_lan_1.pdf`, Câu 2.2. Ma trận y văn bản 8 trường của nhóm có 3 gap: XAI thời gian thực, domain shift, đa nhãn. Gap đa nhãn **không được giải quyết** (mô hình vẫn đơn nhãn softmax) |
| Baseline | KT1 II.2 | KT1 nêu MCF-Net và FGR-Net (hoặc ResNet-18 làm đối chứng) | **Đã chạy FGR-Net; MCF-Net không chạy lại**, chỉ so với số trong bài gốc. ResNet-18 có trong E6 (R0). Macro-F1 0.812 [0.805–0.819]. Theo góp ý của GV (20/12), đã thêm baseline thứ hai E7: hồi quy logistic trên 26 đặc trưng | `e1_results.json`; `e7_summary.csv`; `Milestone3_E7_LogReg_Baseline.ipynb` |
| Cách chia tập / leakage | KT1 Phần IV; KT2 B1 | Theo bệnh nhân. Test là tập test chính thức của EyeQ. Val là 10% số bệnh nhân của train, seed 42 | **Giữ nguyên**, dùng chung cho E1–E7 | E1 [cell 2, dòng 19] `VAL_FRAC`; E1 [cell 4, dòng 35] `GroupShuffleSplit`; E6/E7 [cell 2, dòng 12] `VAL_FRAC = 0.10  # MUST equal E1` |
| Giảm nguy cơ PROBAST+AI: Participants | KT2 C3 | "Giảm thiểu bằng external DRIMDB" | **Đã làm, nhưng không giảm được nguy cơ.** External cho thấy mô hình không chuyển giao sang máy chụp khác (ECE 0.266) | `e4_results.json` |
| Giảm nguy cơ: Predictors | KT2 C3 | "Augment an toàn (không blur/noise)" | **Làm một phần.** E1 vẫn dùng `ColorJitter(brightness=0.1, contrast=0.1)`. Phép này thay đổi đúng các thuộc tính quyết định chất lượng ảnh (độ sáng, độ tương phản). E6 chỉ dùng phép biến đổi hình học | E1 [cell 5, dòng 8]; E6 [cell 5, dòng 8–9] |
| Giảm nguy cơ: Outcome | KT2 C3 | "Phân tích riêng ranh giới Usable" | **Đã làm.** Lỗi Usable↔Good và Reject→Usable được phân tích qua Grad-CAM | `report/…tex:439–452`. Notebook và kết quả: `src/03_Code/Milestone3_E6_GradCAM.ipynb`, `GradCAM_README.md` (nhánh `gd7-ieee-paper`, `31746c70`) |
| Giảm nguy cơ: Analysis | KT2 C3 | Chia chống rò rỉ, calibration, bootstrap CI, external | **Đã làm.** Có thêm paired bootstrap và quy tắc chọn τ trên tập val | `e6_vs_R0_bootstrap.csv`; `e7_paired_bootstrap.csv`; `report/…tex:269–274` |
| Cam kết FAIR trong Phụ lục (25/10) | Phụ lục nộp kèm KT2 | File `eyeq_patient_level_split_v1.csv` kèm MD5 | **Chưa làm.** File không tồn tại. Phép chia được sinh lại trong code mỗi lần chạy. Checksum của dữ liệu đến 28/12 mới được ghi lại (D4) | `git ls-tree -r e7517872` không có file này |

### 0.2. Sổ thay đổi và đính chính

| # | Thay đổi / đính chính | So với (KT1/KT2, mục) | Lý do | Bằng chứng (SHA, file) |
|---|---|---|---|---|
| 1 | **Đính chính:** τ chọn trên tập test (0.30 hoặc 0.40, leak −46%) được thay bằng τ = 0.37 chọn trên tập val. Kết quả chính đổi thành leak −34% | Bản KT2 đã sửa sau SHA nộp, có thêm mục B2′ | Chọn ngưỡng trên tập test là rò rỉ thông tin. Đây là lỗi thượng nguồn được phân tích ở D5 | `e5_threshold_results.json` (`chosen.tau` = 0.3, leak 569); `e5a_tau037_val_selected.json`; commit `ba0a7d601f788ef3573340cda61d60745784c374` |
| 2 | **Đính chính số liệu y văn:** KT2 A2 dòng #1 ghi MCF-Net "Acc ~0,876". Bảng 2 (tr. 7) của bài gốc ghi DenseNet121-MCS Acc **0.9175**, F-measure 0.8551. Con số 0.876 không có trong bài | KT2 A2 #1 | Phát hiện khi tự kiểm số liệu ở B5. Ma trận cuối đã ghi đúng "Acc 0.918, F 0.855" | `report/N03_Literature_Matrix.md:8` (commit `e4c2f66fad628796f6129e91cb88391e968b856a`) |
| 3 | Thêm baseline E7 (hồi quy logistic, 26 đặc trưng) | KT1 II.2 chỉ có FGR-Net | GV yêu cầu ngày 20/12. Kết quả: qua cùng cổng, E7 không khác FGR-Net có ý nghĩa thống kê | `e7_paired_bootstrap.csv` dòng 4: F1 +0.0038 [−0.0032; +0.0107], leak −40 [−86; +8] |
| 4 | Thêm E6 (ResNet18 + HSV/Lab + nhánh high-pass + cross-attention, có nhóm đối chứng R0). Là kết quả bổ sung, chạy 1 seed | KT2 B4 không có | GV gợi ý hướng này | `e6_summary.csv`; `e6_vs_R0_bootstrap.csv` |
| 5 | Bỏ hạng mục "mô hình 2 giai đoạn" | KT2 B4 dòng 6 | Không đủ thời gian. Thay bằng ngưỡng bất đối xứng hậu kiểm (E5a) và focal loss (E5b, kết quả âm tính: leak 1,172) | `e5_improved_results.json` |
| 6 | Độ đo đầu ra của E3 vẫn là lỗi Usable→Good, chưa đổi sang leak như KT2 B2 đã hứa | KT2 B2 ghi chú E3 | Đã chuyển việc đo leak sang E5a, nhưng chưa sửa notebook E3 | `e3_results.json` (`usable_to_good_full` = 781) |
| 7 | Đổi fork và thư mục: KT2 nằm ở `huyismyname/hmyt-project`, thư mục `N03_iqa_eyeq`. Bài nộp cuối nằm ở `kmyquachnguyen219-source/hmyt-project`, thư mục `iqa_eyeq_nhom03`. Vì khác repo nên không dùng được `git mv`. KT2 được chép nguyên byte | Đề KT3 §3.2 | Fork thứ hai được tạo ngày 13/12 cho PR cuối | sha256 `4d5061b6…45bb38` khớp ở cả hai nơi (xem `README.md`) |
| 8 | KT2 còn ô giữ chỗ chưa điền: `[ID…]` ở B4, `[license … — ĐIỀN]` ở C1, `[Đạt/chưa]` ở C4 mục 3 và 5 | KT2 B4, C1, C4 | Nộp vội. Nay đã điền: giấy phép CC BY-NC-SA 4.0 (D2), `requirements.txt` ghim phiên bản (B4) | `kiem_tra_lan_2.md` (không sửa file) |
| 9 | Bổ sung PR-AUC và 95% CI theo bệnh nhân cho độ nhạy Reject | KT1 Câu 1.2 (đề xuất PR-AUC), KT2 B1 | KT1 đã hứa PR-AUC nhưng đến KT2 và báo cáo 20/12 vẫn thiếu | `src/03_Code/E8_reject_ci_prauc.py`, `e8_results.json` |
| 10 | Thu hẹp định nghĩa lỗi nguy hiểm: KT1 tính cả Usable và Reject lọt thành Good; từ KT2 chỉ tính Reject lọt cổng | KT1 Câu 1.2 | Ảnh Usable vẫn đọc được một phần, chi phí thấp hơn | KT2 B1 |
| 11 | Ghi chú: file KT2 đã upload lên Drive và chat sau ngày 09/11 là bản sửa (18,467 byte, có mục E5). Bản tính điểm là bản tại SHA (15,608 byte) | — | Tránh nhầm lẫn khi đối chiếu | `README.md` |

---

## A. Pipeline end-to-end và tái lập

### A1. Bản đồ pipeline

```mermaid
flowchart LR
  S1[HzFu/EyeQ fbe4618<br/>Label_EyeQ_train/test.csv] --> P0
  S2[Kaggle EyePACS<br/>train.zip.001–005] --> P0
  P0[ChuanBi_Data_v2.ipynb<br/>crop viền + resize 512] --> D1[(eyeq_512.zip 1.43 GB<br/>eyeq_labels.csv sha256 fd4add14…)]
  D1 --> SP[Chia theo patient_id<br/>test chính thức + val 10%, seed 42<br/>assert rời nhau]
  SP --> E1[E1 FGR-Net<br/>train trên Train, early stop trên Val]
  E1 --> E2[E2 Temperature T trên Val]
  E2 --> E3[E3 Reject option, τ quantile trên Val]
  E2 --> E5a[E5a ngưỡng Reject τ=0.37 chọn trên Val]
  E1 --> E5b[E5b focal loss]
  SP --> E6[E6 A0–A3 + R0<br/>T, τ trên Val]
  SP --> E7[E7 26 đặc trưng + StandardScaler + LR<br/>C, T, τ trên Val]
  E2 --> E4[E4 DRIMDB external, đóng băng]
  E5a & E6 & E7 --> B[Bootstrap 95% CI / paired bootstrap]
  E5a --> G[Grad-CAM 139 ảnh<br/>Drive N03_E6_gradcam]
  B --> R[report/N03_Fundus_IQA_IEEE.tex<br/>tab:baseline, tab:sweep, tab:compare, tab:e6]
  G --> R
  E4 --> R
```

| Bước | Script / notebook | Đầu vào | Đầu ra (file, checksum) | Nhánh | Phụ trách |
|---|---|---|---|---|---|
| 0. Tải + tiền xử lý | `ChuanBi_Data_v2.ipynb` (**chưa có trong repo**, chỉ có trên Drive/Colab) | CSV nhãn HzFu/EyeQ commit fbe4618b; ảnh Kaggle DR | `eyeq_labels.csv` sha256 `fd4add14c49a7ca3dd5ddfc0718cd209f0e3ee41da94ce9187020b17a1fd4eb9`; `eyeq_512.zip` 1,429,124,412 B, sha256 `d9218edd9f03839b373205918d95481147175eb5f95dc0b818d028230d2304f9`; `drimdb.zip` | Không áp dụng — chạy trên Colab, chưa commit | 20233761 (Drive owner) |
| 1. Chia tập | E1 [cell 3–4] (chép nguyên sang E6, E7) | `eyeq_labels.csv` | Không ghi ra file (sinh lại khi chạy). Output: 11,281/1,262/16,249 ảnh | `submit/…` (commit `39d97af5`) | 20233761 |
| 2. Baseline E1 | `src/03_Code/Milestone3_E1_FGRNet_Reproduce.ipynb` | Bước 1 | `e1_results.json` sha256 `1d39a05c…892189`; `fgrnet_e1_best.pth` (Drive, 113,727,154 B) | `submit/…` | 20233761 |
| 3. Calibration E2 | `Milestone3_E2_Calibration.ipynb` | Checkpoint E1 | `e2_results.json` sha256 `f807ba90…6dbe`; logit val/test (Drive) | `submit/…` | 20233761 |
| 4. Reject option E3 | `Milestone3_E3_RejectOption.ipynb` | Logit E2 | `e3_results.json` sha256 `1e1619d4…3bf8` | `submit/…` | 20233761 |
| 5. External E4 | `Milestone3_E4_DRIMDB_External.ipynb` | Checkpoint E1 + T; DRIMDB | `e4_results.json` sha256 `51d3e4f7…feafed` | `submit/…` | 20233761 |
| 6. Ngưỡng E5a | **Notebook chọn τ trên val không có trong repo.** Repo có `Milestone3_E5a_Threshold_test_sweep_illustrative.ipynb` (bản quét trên test, chỉ minh họa) | Logit E2 | `e5a_tau037_val_selected.json` sha256 `bb53b2b8…2b36c`. File này dựng lại từ ma trận nhầm lẫn trên slide 22, không phải output gốc (xem trường `source`) | `submit/…` (`ba0a7d60`) | 20233761 |
| 7. Focal E5b | `Milestone3_E5b_FocalReject.ipynb` | Bước 1 | `e5_improved_results.json` sha256 `90901c02…3c292d` | `submit/…` | 20233761 |
| 8. E6 | `Milestone3_E6_MultiColorSpace_XAttn.ipynb`, `E6_cell12c_vs_R0.py` | Bước 1 + logit E2 | `e6_summary.csv`, `e6_paired_bootstrap.csv`, `e6_vs_R0_bootstrap.csv` | `submit/…` (`ba0a7d60`) | 20233761 |
| 9. E7 | `Milestone3_E7_LogReg_Baseline.ipynb` | Bước 1 + logit E2 | `e7_summary.csv`, `e7_paired_bootstrap.csv`, `e7_lr_coefficients.csv` | `submit/…` (`ba0a7d60`) | 20233761 |
| 10. Grad-CAM | `src/03_Code/Milestone3_E6_GradCAM.ipynb` | Checkpoint E1 | `e6_gradcam_results.json`, `gradcam_selected.csv` (139 ảnh), `GradCAM_README.md`. Bản đồ có chứa ảnh nên chỉ để trên Drive `N03_E6_gradcam/` | `gd6-evaluation-xai` → `gd7-ieee-paper` (PR #1, #2) | 20233768 (chạy, 10/12); 20233774 (đưa vào repo, 28/12) |
| 11. Bài báo | `report/N03_Fundus_IQA_IEEE.tex` (+ `E6_section_v2.tex`, `e7_numbers.tex`) | Các file kết quả trên | `N03_Fundus_IQA_IEEE.pdf` | `submit/…` (`e4c2f66f`) | 20233761 |

### A2. Điểm kiểm soát

| Bước phụ thuộc dữ liệu | Fit trên tập nào | file:dòng |
|---|---|---|
| Crop viền đen + resize 512 | Không học từ dữ liệu: ngưỡng cố định `a.sum(2)>20` áp dụng cho từng ảnh riêng lẻ | `ChuanBi_Data_v2.ipynb [cell 14, crop_and_resize]` |
| Chuẩn hóa ImageNet mean/std | Hằng số, không fit | E1 [cell 5, dòng 12] |
| Augmentation (flip H/V, xoay 15°, ColorJitter 0.1) | **Chỉ Train**: `train_tf` cho train, `eval_tf` cho val/test | E1 [cell 5, dòng 4–10, 21] |
| Trọng số lớp trong loss | Tính từ `train_data` | E1 [cell 7, dòng 2–8]; E6 [cell 8, dòng 21] `class_weights(train_data)` |
| Early stopping / chọn checkpoint | Macro-F1 trên **Val** | E1 [cell 8] |
| Temperature T | **Val** (LBFGS, tối thiểu NLL) | E2 [cell 9, dòng 2–9] trên `logit_val` (E2 [cell 7, dòng 11]); E6 [cell 9, dòng 5, 48]; E7 [cell 7, dòng 5, 48] |
| Ngưỡng τ của E3 | Quantile của `conf_val` (**Val**) | E3 [cell 6, dòng 6] |
| Ngưỡng τ Reject (E5a/E6/E7) | **Val**. Quy tắc: lấy τ lớn nhất sao cho recall Reject trên val ≥ 0.80 | E6 [cell 2, dòng 28] `RECALL_TARGET`; E6 [cell 9, dòng 21–22, 51]; E7 [cell 7, dòng 21, 51]. Cảnh báo: bản E5a gốc trước 20/12 chọn τ trên test (D5) |
| StandardScaler (E7) | Nằm trong `make_pipeline`, fit trên `X_tr` | E7 [cell 6, dòng 3–4, 7] |
| Siêu tham số C (E7) | Quét `C_GRID` trên **Val**, refit trên Train | E7 [cell 2, dòng 14]; E7 [cell 6, dòng 6–11] |
| Imputer / chọn đặc trưng / SMOTE | Không áp dụng — không dùng. E7 assert không có NaN | E7 [cell 5, dòng 89–90] |

- **assert không trùng ID** (cả 3 cặp): `Milestone3_E1_FGRNet_Reproduce.ipynb [cell 4, dòng 41–43]`

  ```python
  assert ptr.isdisjoint(pva), 'LEAK: train/val share patients'
  assert ptr.isdisjoint(pte), 'LEAK: train/test share patients'
  assert pva.isdisjoint(pte), 'LEAK: val/test share patients'
  ```

  `patient_id` = phần trước dấu `_` của tên ảnh, nên hai mắt trái/phải của một người luôn cùng một tập (E1 [cell 3, dòng 29–31]). Ngoài ra có bước loại bệnh nhân xuất hiện ở cả train pool và test (E1 [cell 4, dòng 29–32]); khi chạy, số bệnh nhân bị loại là 0. Output đã lưu ở E6/E7 [cell 4]: `patients tr/va/te = 7752/862/12048 | PASS`. E6 còn assert thứ tự test và val trùng với E2 (E6 [cell 10, dòng 9–10]).
  **Chưa kiểm tra:** ảnh trùng hoặc gần trùng giữa các tập theo nội dung (perceptual hash). Phép kiểm tra hiện chỉ dựa trên ID.
- **T0 và các biến có tại T0:** T0 là ngay sau khi chụp, trước khi mô hình chẩn đoán DR chạy. Tại T0 chỉ có **điểm ảnh**. 26 đặc trưng của E7 đều tính từ điểm ảnh (E7 [cell 5, dòng 2–14]). `DR_grade` (độ DR, chỉ có sau khi chẩn đoán) **có** trong CSV nhưng bị bỏ khỏi đầu vào vì E1 chỉ giữ 3 cột `image`, `quality`, `split` (E1 [cell 4, dòng 5]). `quality` là kết cục, do chuyên gia gán sau khi chụp.
- **Ngưỡng quyết định chọn trên tập nào:** Val, xem bảng trên. Bản quét trên test chỉ còn ở dạng minh họa: `Milestone3_E5a_Threshold_test_sweep_illustrative.ipynb`, có ghi chú ở `README.md:79`.

### A3. Tái lập từ clone sạch

- **Lệnh tái lập:** chưa có một lệnh duy nhất. Pipeline gồm 8 notebook Colab chạy lần lượt với *Runtime → Run all* (`README.md:54–89`):

  ```bash
  git clone -b submit/iqa_eyeq-nhom03 https://github.com/kmyquachnguyen219-source/hmyt-project
  pip install -r submissions/iqa_eyeq_nhom03/requirements.txt
  # đặt eyeq_512.zip + eyeq_labels.csv vào MyDrive/eyeq_dataset/, rồi Run all E1 → E7 trên Colab
  ```

- **Môi trường:**
  - Python: Không áp dụng — notebook không ghi phiên bản Python (metadata `language_info` trống). Đây là khoảng trống.
  - `requirements.txt` ghim 11 gói (torch==2.15.0, scikit-learn==1.9.1, …). Các phiên bản này là bản đã smoke test E6/E7. E1–E5 chạy bằng runtime Colab tại thời điểm chạy và không ghi phiên bản (`requirements.txt:1–2`).
  - Seed 42: E1 [cell 1, dòng 12–14]; E7 [cell 1, dòng 14–15].
  - Phần cứng: E6 R0 chạy trên GPU NVIDIA L4 23.7 GB (E6 [cell 1], output). README ghi "A100" (`README.md:57`), chỗ này lệch. E7 chạy trên 12 CPU.
  - Thời gian chạy: E6-R0 9 epoch, 1,091 s (log E6). E7 trích đặc trưng 133 + 15 + 192 s (E7 [cell 5], output). Thời gian E1 không có vì notebook không lưu output.

| Chỉ số | KT2 B1 | Báo cáo hiện tại | Chạy lại (ngày, SHA) | Chênh lệch và lý do |
|---|---|---|---|---|
| Cỡ mẫu tr/va/te (ảnh) | 11,281 / 1,262 / 16,249 | Như KT2 (`tex:339`) | 20/12, E6 và E7 [cell 4] tại `ba0a7d60`: 11,281 / 1,262 / 16,249 | 0 — phép chia tất định (seed 42) |
| Macro-F1 E1 | 0.812 [0.805–0.819] | 0.812 | 20/12, E7 tính lại từ logit E2: 0.8121 [0.805–0.819] (`e7_summary.csv` dòng 2) | 0 — cùng checkpoint, không train lại |
| Leak E1 | 1,052 | 1,052 | 20/12, `e7_summary.csv`: 1,052 | 0 |
| T | 0.831 (E2) | 0.831 | 20/12, E7 [cell 8] và E6: **T = 0.813** | −0.018. E2 fit bằng `torch.optim.LBFGS`, E6/E7 dùng hàm `fit_temperature` viết lại. Nhóm chưa xác định nguyên nhân chính xác (bộ tối ưu hay điều kiện dừng). Nhãn argmax không đổi |
| Leak E5a (τ = 0.37) | Không áp dụng — KT2 chưa có E5a | 699 (−34%) | 20/12, E7 [cell 8]: **707** (−33%) | +8 ảnh, do T khác nhau (0.831 so với 0.813) đẩy một số ảnh qua ngưỡng. Bài báo dùng 699, lấy từ lần chạy E5a gốc mà code không có trong repo |
| Leak E5a với đúng T = 0.831 | Không áp dụng | 699; độ nhạy 0.783; Usable bị chặn 570 | 28/12, `E8_reject_ci_prauc.py` từ logit test chạy lại ngày 10/12: **698**; 0.783; 572 | −1 ảnh. Kết quả trong bài báo **tái lập được** khi dùng đúng T của E2. Lệch 1–2 ảnh do suy luận lại trên GPU |
| Usable bị chặn E5a | Không áp dụng | 570 | 564 | −6, cùng nguyên nhân |
| Huấn luyện lại E1 từ đầu | — | — | Chưa làm | Chưa kiểm chứng được: cuDNN không tất định và runtime Colab đã đổi phiên bản |

---

## B. Review

### B1. Review tự động

- SHA được review: `e75178728fef77d1acdceaa97d7c80b1eb4d921c` · Ngày chạy: 28/12/2026 · Lệnh: cây làm việc của fork được chép vào bản clone `fossbk-spec/hmyt-project@1e80ef79` rồi chạy:

  ```bash
  python scripts/validate_submission.py submissions/iqa_eyeq_nhom03      # → [PASSED]
  python scripts/review_project.py submissions/iqa_eyeq_nhom03 --milestone final
  ```

  Tổng: ✅ 29 · ⚠️ 11 · ❌ 0 · 👤 6 · ➖ 5. **Chưa chạy `--online`**: môi trường chạy chặn Crossref và GitHub API. Vì công cụ chạy trên bản chép không có `.git`, check `I.CONTRIBUTION` báo "0 commit". Số commit thật nằm ở C2.

| Tiêu chí (M1–M4, FINAL) | 🟢/🟡/🔴 | Ghi chú |
|---|---|---|
| M0 Cấu trúc & thông tin bài nộp | 🟡 | ⚠️ `S.MANIFEST` |
| M1 Tính cấp thiết & phát biểu bài toán | 🟢 | |
| M1 Khảo sát y văn | 🟢 | |
| M1 EDA | 🟢 | |
| M1 Kỷ luật Git & báo cáo tuần | 👤 | Tự đánh giá ở C2: yếu |
| M2 Zero-Leakage | 🟢 | 3/3 check |
| M2 Tiền xử lý đặc thù y sinh | 🟢 | |
| M2 Baseline | 🟢 | |
| M2 Pull Request & Review | 👤 | Tự đánh giá ở B3: chưa đạt |
| M3 Tính sáng tạo | 👤 | |
| M3 Ablation | 🟡 | ⚠️ `M3.ABLATION` |
| M3 Huấn luyện & chống quá khớp | 🟢 | |
| M3 MLOps tracking | 🟡 | ⚠️ `M3.TRACKING` |
| M4 Đa độ đo + CI | 🟡 | ⚠️ `M4.METRICS` |
| M4 XAI | 🟡 | ⚠️ `M4.XAI`; 👤 `M4.XAI_CASES` |
| M4 Error analysis | 🟢 | |
| FINAL Bài báo IEEE | 🟡 | ⚠️ `F.PAPER_STRUCTURE`, `F.CREDIT` |
| FINAL Tái lập | 🟡 | ⚠️ `F.README_RUN`, `F.ABS_PATH`, `F.NOTEBOOK_EXEC` |
| FINAL Slide | 🟢 | |
| FINAL Vấn đáp | 👤 | |
| Liêm chính (Phần IV) | — | ⚠️ `I.CITATION_INTEGRITY`. ✅ `I.RESULT_TRACE`: 74/81 số liệu truy được |

### B2. Xử lý phát hiện

| Mã check | Mức (❌/⚠️) | file:dòng | Lỗi thật / dương tính giả | Hành động (SHA sửa / giải trình) | Người xử lý | Kết quả review lại |
|---|---|---|---|---|---|---|
| `S.MANIFEST` | ⚠️ | Tên thư mục `iqa_eyeq_nhom03` ≠ `iqa_fundus_nhom03`; `submission.json` có `topic_slug` = `iqa_fundus` | **Lỗi thật** | Giải trình: PR cuối #42 đã mở với đường dẫn này từ 20/12. Đổi tên sẽ làm hỏng các link trong README và báo cáo. Kế hoạch: `git mv submissions/iqa_eyeq_nhom03 submissions/iqa_fundus_nhom03` trong một commit riêng trước khi GV chấm PR #42. | 20233761 | Vẫn ⚠️ (28/12) |
| `M3.ABLATION` | ⚠️ | Công cụ chỉ thấy `report/…tex:334` | **Dương tính giả một phần.** Bảng ablation có tồn tại: E6 A0–A3 so với R0 (`E6_section_v2.tex:22–51`, `tab:e6`, `tab:e6r0`), chuỗi E1→E2→E5a (`tex:323–333`), E5b. Nhưng file này được nạp bằng `\input`, nên regex của công cụ không đọc tới. **Phần lỗi thật:** chưa có ablation "bỏ augmentation" hay "bỏ decoder FGR-Net" | Giải trình. Không train thêm trước Final | 20233761 | Không áp dụng — không sửa |
| `M3.TRACKING` | ⚠️ | E1 [cell 8, dòng 35] `to_csv(… 'train_history.csv')` | **Lỗi thật** (không có W&B/TensorBoard) | Giải trình: chỉ log ra CSV. Hơn nữa file `train_history` cũng chưa được commit. Kế hoạch: commit các CSV log từ Drive | 20233761 | Vẫn ⚠️ (28/12) |
| `M4.METRICS` | ⚠️ | Thiếu PR-AUC; E1 [cell 1, dòng 10] chỉ import `f1_score, confusion_matrix` | **Lỗi thật** | **Đã sửa ở commit KT3:** thêm `src/03_Code/E8_reject_ci_prauc.py` và `e8_results.json`. PR-AUC (Reject so với phần còn lại) = 0.884 [0.874–0.893], ROC-AUC = 0.956. Chưa tính cho E7 | 20233761 | ✅ (28/12) |
| `M4.XAI` | ⚠️ | Công cụ chỉ thấy attention weights ở E6 [cell 7, dòng 34] | **Lỗi thật về bằng chứng.** Grad-CAM đã làm (139 bản đồ, `tex:439–452`) nhưng tại `e7517872` notebook và kết quả chỉ nằm trên Drive | **Đã sửa sáng 28/12:** thêm `Milestone3_E6_GradCAM.ipynb`, `e6_gradcam_results.json`, `gradcam_selected.csv`, `GradCAM_README.md` qua PR #1 và #2 (`31746c70d7d2e51075e09f15d7da9f8d7755d085`) | 20233774 | Đã có đủ file ở `gd7-ieee-paper` |
| `F.PAPER_STRUCTURE` | ⚠️ | Báo thiếu "References" | **Dương tính giả.** Bài báo dùng `\begin{thebibliography}` (`tex:615–685`). IEEEtran tự in tiêu đề "References" nên trong `.tex` không có dòng `\section{References}` để công cụ tìm thấy | Giải trình | 20233761 | Không áp dụng |
| `F.CREDIT` | ⚠️ | Không có mục CRediT | **Lỗi thật** | Thêm bảng CRediT ở C3 vào `README.md` và một đoạn "Author contributions" trước `\begin{thebibliography}`. Bài báo chưa sửa | 20233761 | Công cụ báo ✅ vì gặp từ "CRediT" trong file KT3 này; bài báo vẫn thiếu mục |
| `F.README_RUN` | ⚠️ | `README.md:54` | **Lỗi thật** (không có một lệnh duy nhất) | Giải trình: pipeline phụ thuộc Colab + Drive (`README.md:87–89`). Kế hoạch có thể làm: `jupyter nbconvert --execute` theo thứ tự E1…E7 trong một `run_all.sh`, đọc biến môi trường `DATA_ROOT` | 20233761 | Chưa sửa, vẫn ⚠️ (28/12) |
| `F.ABS_PATH` | ⚠️ | E1 [cell 1, dòng 23] `drive.mount`; [cell 2, dòng 2] `DRIVE_ROOT` | **Lỗi thật, nhẹ.** Đường dẫn `/content/drive/...` chỉ chạy được trên Colab | Như dòng trên: thay bằng `os.environ.get('DATA_ROOT', '/content/drive/MyDrive/eyeq_dataset')` | 20233761 | Chưa sửa, vẫn ⚠️ (28/12) |
| `F.NOTEBOOK_EXEC` | ⚠️ | E1–E4: 10/10 ô chưa chạy | **Lỗi thật.** Bản trong repo là bản sạch output. Bản có output nằm trên Drive (ví dụ E1 trên Drive dung lượng 73,338 B so với 22,823 B trong repo) | Kế hoạch: tải bản có output từ Drive (`milestone3_e1/` …) và commit đè. Chưa làm tại thời điểm nộp KT3 | 20233761 | Vẫn ⚠️ (28/12) |
| `I.CITATION_INTEGRITY` | ⚠️ | 1/16 mục `.bib` không có DOI: `guo2017calibration` (`references.bib:54–58`) | **Dương tính giả.** Bài ICML 2017 đăng trên PMLR, vol. 70, và PMLR không cấp DOI. File `.bib` đã ghi `note = {PMLR 70; no DOI}` | Giải trình | 20233761 | Không áp dụng |

### B3. Review nội bộ qua PR

**Tại SHA `e7517872` (20/12): chưa có PR nội bộ nào.** Toàn bộ 40 commit là upload web, không có merge commit. Sáng 28/12 nhóm mở và merge hai PR nội bộ trên fork, từ `gd6-evaluation-xai` vào `gd7-ieee-paper`:

| PR (link) | Tác giả | Reviewer | Nội dung review chính | Commit sửa | Bài học |
|---|---|---|---|---|---|
| [#1](https://github.com/kmyquachnguyen219-source/hmyt-project/pull/1) `feat(xai): add Grad-CAM results`, merge `53172531` | 20233774 | Chưa xác nhận được người review; 20233774 tự merge | Không trích ở đây vì chưa xác nhận được nhận xét nào | `fdf3642c` "docs(xai): describe Grad-CAM result files": giải thích cách chọn 139 ảnh (seed 42) và ý nghĩa từng cột | File kết quả phải kèm mô tả cách tạo thì người khác mới đọc được |
| [#2](https://github.com/kmyquachnguyen219-source/hmyt-project/pull/2) `feat(xai): add Grad-CAM notebook`, merge `31746c70` | 20233774 | Như trên | Như trên | `58260e23` "docs(xai): add rerun steps and check result": thêm cách chạy lại và ma trận đối chiếu với E1 (mỗi ô lệch tối đa 2 ảnh) | Kiểm lại checkpoint trước khi giải thích mô hình |

**Tự đánh giá: đạt một phần.** Có 2 PR và mỗi PR có commit bổ sung trước khi merge, nhưng chưa có bằng chứng về vòng review của một thành viên khác. Lỗi chọn τ trên test (D5) là loại lỗi mà một PR có người đọc lại đáng lẽ phát hiện được. Việc còn lại: đưa output E1–E4 vào repo, thêm mục CRediT vào bài báo.

### B4. Biomedical Reproducibility Checklist

| Mục | Đạt / Chưa | Bằng chứng | Kế hoạch nếu Chưa |
|---|---|---|---|
| Dữ liệu được phép dùng; nguồn, phiên bản, link; không định danh | **Đạt một phần** | EyeQ: CC BY-NC-SA 4.0 (README của HzFu/EyeQ, mục License), nhãn tại commit fbe4618b. Ảnh theo điều khoản cuộc thi Kaggle. `src/04_Dataset/N03_Datasheet_EyeQ.md:105–108`. **Chưa có:** giấy phép của gói DRIMDB trên Kaggle | Ghi giấy phép DRIMDB từ trang Kaggle vào datasheet |
| Chia theo bệnh nhân + assert | Đạt | E1 [cell 4, dòng 41–43]; output E6/E7 [cell 4] `PASS` | — |
| Scaler/Imputer/chọn đặc trưng/SMOTE chỉ fit trên Train | Đạt | E7 [cell 6, dòng 3–7] scaler nằm trong `make_pipeline`; T và τ fit trên Val (A2) | — |
| Cố định random seed | Đạt (trừ GPU) | E1 [cell 1, dòng 12–14]; E7 [cell 1, dòng 14–15]. Không đặt `cudnn.deterministic` | Nêu trong phần hạn chế |
| requirements.txt cố định phiên bản; README có lệnh tái lập | **Chưa** | Đã ghim 11 gói (`requirements.txt`). Không có một lệnh duy nhất; Python không ghi phiên bản (A3) | Xem B2 `F.README_RUN` |
| Sens, Spec, F1, ROC-AUC, PR-AUC + 95% CI | **Đạt cho mô hình chính, một phần cho các mô hình khác** | Có sens/spec theo lớp (`e1_results.json`), macro-F1 kèm CI, AUC DRIMDB kèm CI (`e4_results.json`). Bổ sung ở KT3 (`e8_results.json`, bootstrap 2,000 lần theo bệnh nhân): độ nhạy Reject E1 0.673 [0.656–0.690], E5a 0.783 [0.768–0.799]; PR-AUC Reject 0.884 [0.874–0.893]. **Thiếu:** PR-AUC cho E6, E7 | Tính tương tự từ logit E6, E7 |
| XAI + phân tích lỗi | **Đạt một phần** | `tex:439–452`: 139 bản đồ; cả 79 ca Reject→Good có P(Reject) < 0.05; 353/973 ca Reject→Usable vượt τ. Notebook: `Milestone3_E6_GradCAM.ipynb` (`31746c70`) | Chưa có nhận xét của bác sĩ về bản đồ |
| Số liệu truy vết được tới output | **Đạt một phần** | `I.RESULT_TRACE` 74/81. Riêng `e5a_tau037_val_selected.json` là file dựng lại, không phải output gốc (A3) | `E8_reject_ci_prauc.py` tính lại được 698 so với 699 |
| Trích dẫn có trong .bib, DOI đã xác minh | Đạt một phần | 15/16 mục có DOI. `--online` chưa chạy | Chạy `--online` |
| AI Disclosure + docs/ai_disclosure_log.md | Đạt | `tex:600`; `docs/ai_disclosure_log.md` (commit `643eaec8`) | — |

### B5. Review lại y văn

- **Bài thêm / bỏ giữa KT1 và KT2, lý do:** không thêm, không bỏ bài nào. So với bản ma trận 8 trường nhóm lập ở các tuần đầu (KT1 chỉ liệt kê 8 trường, không kèm ma trận đã điền), hai bản cùng có 10 bài: Coyner 2019, Fu 2019, Pérez 2020, Shi 2022, Abramovich 2023, Guo 2024, Khalid 2024 ×2, Oh 2025, Wang 2025. Phần thay đổi là các cột. Bản 8 trường có Modality và XAI. KT2 A2 bỏ hai cột đó, thêm "Giao thức chia DL", "Thẩm định" và "DOI" để làm bằng chứng cho gap G1 và G3.

| # bài | Số liệu trong ma trận | Vị trí trong PDF gốc | Khớp? |
|---|---|---|---|
| 1 (Fu 2019, MCF-Net) | F1 ~0.855 (KT2 A2) | Bảng 2, tr. 7: DenseNet121-MCS, F-measure 0.8551 | **Khớp** (làm tròn). Cùng dòng, "Acc ~0.876" **không khớp**: bài ghi 0.9175 (đính chính 0.2 #2) |
| 3 (Khalid 2024, VISTA) | Acc 0.9066 | Abstract, tr. 1 | Khớp |
| 2 (Khalid 2024, FGR-Net) | F1 0.8782 | Bảng 4, tr. 9, dòng "Autoencoder_Vgg16 (FGR-Net)" EyeQ; lặp lại ở Bảng 6, tr. 11 | Khớp |

- **Cách chọn ngẫu nhiên 3 số liệu:** lập danh sách 9 số liệu định lượng trong các dòng #1–#4 của KT2 A2, rồi chạy `python3 -c "import random; print(random.Random(2026).sample(C,3))"` với `C` là danh sách đó. Kết quả: `['#1 MCF-Net F1 0.855', '#3 VISTA Acc 0.9066', '#2 FGR-Net F1 0.8782']`. Số trang lấy bằng `pdftotext -layout -f p -l p` cho từng trang và `grep`.
- **Kết quả kiểm DOI (`--online`):** chưa chạy (B1). Offline: 15/16 mục có trường `doi`; mục còn lại là `guo2017calibration`, không có DOI (B2).
- **So sánh với y văn bằng kết quả cuối, các điểm không công bằng:** E5a đạt macro-F1 0.818 và E6-A1 đạt 0.877 (1 seed). FGR-Net tự báo 0.878 (Bảng 4), VISTA 0.887, MCF-Net 0.855. Những điểm làm phép so sánh không công bằng:
  1. Các bài gốc không nói rõ có chia theo bệnh nhân hay không. Nhóm chia theo bệnh nhân và dùng 10% train làm val, nên train ít hơn tập train chính thức 1,262 ảnh.
  2. Nhóm tái lập FGR-Net (encoder VGG16 + decoder, thêm BatchNorm), không chạy mã gốc.
  3. Metric chính của nhóm (leak, độ nhạy Reject) không có trong bài nào, nên không so trực tiếp được.
  4. E6 chỉ chạy 1 seed.
  5. E7 cho thấy phần lớn khoảng cách đến từ giao thức đánh giá: một hồi quy logistic qua cùng cổng không khác FGR-Net có ý nghĩa thống kê.

---

## C. Quản lý dự án

### C1. Kế hoạch so với thực tế

Ngày dự kiến được quy đổi từ "Tuần N" của KT2 B4, **giả định Tuần 1 bắt đầu thứ Hai 07/09/2026**, nên Tuần N kết thúc ngày 07/09 + 7N − 1. Ngày thực tế lấy theo ngày tạo file kết quả trên Drive (UTC) và ngày commit.

| Việc | Phụ trách | Mốc | Ngày dự kiến (KT2) | Ngày xong | Bằng chứng | Lệch (ngày) + lý do |
|---|---|---|---|---|---|---|
| EDA, tổng quan y văn, khoảng trống | 20233761 (KT2 để trống `[ID…]`) | M1 | Tuần 1–3 (27/09) | 20/09 (Colab) | `ChuanBi_Data_EyeQ_DRIMDB (1).ipynb` trên Drive (20/09); ma trận vào repo ngày 20/12 (`e4c2f66f`) | −7 so với kế hoạch; +84 tính theo ngày vào repo (chỉ commit cuối kỳ) |
| Chuẩn bị dữ liệu EyeQ 512 px | 20233761 | M1 | Tuần 3 (27/09) | 04/10 | `eyeq_512.zip`, `eyeq_labels.csv` trên Drive (04/10 07:09) | +7: lần đầu giải nén `train.zip.00x` bằng 7z bị lỗi; sửa bằng `cat` rồi `unzip` (`ChuanBi_Data_v2.ipynb [cell 0]`) |
| Baseline FGR-Net chống rò rỉ | 20233761 | M2 | Tuần 5–6 (18/10) | 10/10 | `e1_results.json` trên Drive (10/10 04:43); repo `39d97af5` (13/12) | −8 |
| Calibration + reject option | 20233761 | M3 | Tuần 7–10 (15/11) | 18/10 | `e2_results.json`, `e3_results.json` (18/10) | −28 cho phần chạy. Việc đổi độ đo E3 sang leak (KT2 B2) **chưa làm** |
| External DRIMDB | 20233761 | M3 | Tuần 10 (15/11) | 18/10 | `e4_results.json` (18/10 17:12) | −28. Việc "kiểm tra thành phần DRIMDB" **chưa làm** |
| Chi phí bất đối xứng / 2 giai đoạn | 20233761 | M3 | Tuần 11–12 (29/11) | 21/11 (quét trên test); 20/12 (τ chọn trên val) | `e5_threshold_results.json` (21/11); `e5a_tau037_val_selected.json` (`ba0a7d60`) | −8 cho bản đầu; **+21** cho bản đúng (D5). Mô hình 2 giai đoạn bị bỏ |
| XAI (Grad-CAM) + phân tích lỗi Reject | 20233768 | M4 | Tuần 11–12 (29/11) | 10/12 | Drive `N03_E6_gradcam/` (10/12, 20233768); `tex:439`; vào repo 28/12 (`31746c70`, 20233774) | +11. Nhóm không ghi lại lý do |
| Paper IEEE + dọn repo tái lập | 20233761, 20233768 | Final | Tuần 13–15 (20/12) | 20/12 (repo); 27/12 (Assignment) | `e4c2f66f`, `643eaec8`, `e7517872`; PR #42 | 0 |
| *Phát sinh:* E6 đa không gian màu + R0 | 20233761 | M3 bổ sung | — | 17/12 | `e6_R0_results.json` trên Drive (17/12 03:03); repo `ba0a7d60` | Không áp dụng — GV gợi ý sau KT2 |
| *Phát sinh:* E7 hồi quy logistic, datasheet, TRIPOD+AI | 20233761 | Final | — | 20/12 | `e7_results.json` trên Drive (20/12 03:43); `2954511e` | Không áp dụng — góp ý của GV ngày 20/12 |
| *Phát sinh:* KT3 | 20233761 | KT3 | 28/12 (GV gia hạn đến 12:00) | 28/12 | File này | 0 |

### C2. Kỷ luật Git

| Nhánh | Có? | SHA cuối |
|---|---|---|
| gd1-proposal | Không | — |
| gd2-dataset-eda | Không | — |
| gd3-… | Không | — |
| gd4-… | Không | — |
| gd5-proposed-model | **Có, trên fork khác** (`huyismyname/hmyt-project`) | `1302f3ca7cefcf7f886bf1dd7798a007e076d831` (09/11) |
| gd6-evaluation-xai | **Có** (28/12) | `58260e234608dda805f171b69287bb9d1d470889` |
| gd7-ieee-paper | **Có** (28/12) | `31746c70d7d2e51075e09f15d7da9f8d7755d085` |
| submit/iqa_eyeq-nhom03 (nhánh nộp) | Có | `36802f12219cb6933465431b1555294d03a9a69f` (28/12), trước lần cập nhật cuối của file này |

- **Issue báo cáo tuần:** nhóm không dùng Issue để báo cáo tuần. Báo cáo tuần được nộp dạng file trên Drive cho các tuần W2, W3, W4, W5, W6, W7, W12: **7/15 tuần có bằng chứng, 0/15 dưới dạng Issue**.
- **Commit đúng quy ước:** **10/53 = 18.9%** (không tính merge commit, đến `36802f12`). Nhánh nộp: 1/41; gd5: 5/8; gd6: 4/4. Đến hết 20/12 chỉ là 5/48 = 10.4%. Lệnh đếm:

  ```bash
  RX='^(feat|fix|docs|chore|refactor|test|perf|style|ci|build|exp|data)(\([^)]+\))?: .+'
  git log --format=%s origin/main..submit/iqa_eyeq-nhom03 | grep -cE "$RX"                    # 1 / 41
  git -C ../hfork log --format=%s origin/main..origin/gd5-proposed-model | grep -cE "$RX"     # 5 / 8
  ```

- **Commit theo thành viên** (`git shortlog -sn origin/main..<nhánh>`, tên thay bằng alias): M-A (20233761) 16 commit trên nhánh nộp, tất cả ngày 20/12, cộng 8 commit trên gd5 ngày 09/11, và 1 commit ngày 28/12, tổng 25. M-B (20233768) 24 commit, ngày 13–14/12. M-C (20233774) 4 commit và 2 merge trên gd6/gd7, ngày 28/12.

**Tự đánh giá:** Git chỉ được dùng làm nơi nộp cuối kỳ, không phải nơi làm việc hằng ngày. Đến 20/12, 40/40 commit trên nhánh nộp là upload qua web. Commit dồn vào vài ngày: 09/11, 13–14/12, 20/12 và 28/12. Nhánh gd6, gd7 và PR nội bộ chỉ có từ sáng 28/12. Công việc thật diễn ra trên Colab và Drive (xem các mốc ở C1).

### C3. Vai trò và đóng góp

KT2 khai 4 vai trò: Project Lead / ML, Data & Preprocess, Eval & XAI, Docs & MLOps. Bảng dưới gắn mỗi vai trò với nhãn CRediT tương ứng.

| Vai trò CRediT | MSSV/alias | Sản phẩm chính | Bằng chứng | Khác KT1? |
|---|---|---|---|---|
| Project Lead / ML: Conceptualization, Methodology, Software, Formal analysis, Writing – original draft | 20233761 | E1–E7, bài báo, slide | Chủ sở hữu trên Drive của toàn bộ file kết quả E1–E7; 16 + 8 commit; `e4c2f66f` | KT1 không có bảng đóng góp để so |
| Data & Preprocess: Data curation, Investigation | KT2 ghi 20233768 | Chuẩn bị dữ liệu | `eyeq_512.zip` trên Drive thuộc tài khoản của 20233761 (04/10). Không có bằng chứng trên Drive cho phần của 20233768 ở việc này | Có, so với KT2 |
| Eval & XAI: Validation, Visualization | KT2 ghi 20233774. **Thực tế:** Grad-CAM do 20233768 làm | Grad-CAM, phân tích lỗi | Drive `N03_E6_gradcam/` thuộc tài khoản 20233768 (10–13/12) | **Có thay đổi** so với KT2: 20233768 chạy Grad-CAM; 20233774 đưa notebook, kết quả và tài liệu vào repo (PR #1, #2) |
| Docs & MLOps: Data curation (repo), Writing – review & editing, Project administration | 20233768 (repo), 20233774 (theo KT2) | Dựng repo nộp, README, `submission.json` | 24 commit của 20233768 (13–14/12): `a56649b7` "Create submission.json", `d2e7b390` "Create README.md". 20233774: đồng tác giả các báo cáo tuần W2–W7, W12 (tên trên file Drive); 4 commit và 2 PR ngày 28/12 (`94750d0e`, `fdf3642c`, `96f3d752`, `58260e23`) | KT1 không có bảng đóng góp để so |

> Đóng góp trên repo của 20233774 chỉ bắt đầu từ ngày 28/12; trước đó phần việc của thành viên này không có dấu vết commit. Nhóm ghi nhận điểm này để thầy đối chiếu.

### C4. Rủi ro và nhật ký quyết định

| Rủi ro (KT2 B5) | Điều đã xảy ra | Cách xử lý | Bằng chứng |
|---|---|---|---|
| (i) Kết quả nằm trên Colab/Drive, cần commit để truy vết | **Đã xảy ra một phần.** JSON/CSV được commit ngày 13/12 và 20/12. Vẫn còn ngoài repo: output của E1–E4, notebook chọn τ trên val của E5a, `ChuanBi_Data_v2`, log huấn luyện | Commit JSON kết quả; ghi rõ trong README | `README.md:87–89`; B2 |
| (ii) Gói DRIMDB trên Kaggle có 651 ảnh so với khoảng 216 của bản gốc, nghi có ảnh tăng cường | Không kiểm tra thêm. Kết quả external được nêu là kết quả tham khảo | Đưa vào phần hạn chế | `tex:513–527`; `e4_results.json` `n` = 651 |
| (iii) Nhãn Usable chủ quan | **Đã xảy ra.** Lỗi tập trung ở ranh giới: 781 ảnh Usable→Good, 973 ảnh Reject→Usable | Phân tích Grad-CAM; dùng leak làm metric thay cho accuracy | `e1_results.json` |
| Câu hỏi cho GV: giữ test chính thức hay tự chia 70/15/15 | Giữ test chính thức | — | E1 [cell 4, dòng 16–20] |

| Ngày | Quyết định | Phương án đã cân nhắc | Lý do chọn | Bằng chứng |
|---|---|---|---|---|
| 04/10 | Lưu dữ liệu dạng **một file zip ảnh 512 px** trên Drive | (a) 28k ảnh lẻ trên Drive; (b) ảnh gốc độ phân giải đầy đủ | Ghi ảnh lẻ lên Drive chậm và dễ treo; ảnh gốc cần khoảng 70 GB đĩa | `ChuanBi_Data_v2.ipynb [cell 0, cell 18]`; `eyeq_512.zip` 1.43 GB |
| 10/10 | **Test chính thức của EyeQ + val 10% theo bệnh nhân** | Tự chia 70/15/15 theo bệnh nhân | Giữ khả năng so với y văn; tập test chính thức đã rời nhau theo bệnh nhân (0 bệnh nhân trùng) | E1 [cell 4, dòng 16–20, 29–32]; overlap = 0 |
| 09/11 | **Leak làm metric an toàn chính**, thay cho macro-F1 | Accuracy, macro-F1, Usable→Good | Chi phí bất đối xứng (0.1) | KT2 B1 |
| 20/12 | **τ chọn trên val** (τ lớn nhất có recall Reject trên val ≥ 0.80) | Giữ τ = 0.30 hoặc 0.40 quét trên test | Chọn trên test là rò rỉ | `tex:269–274`; `ba0a7d60` |
| 16–17/12 | Thêm nhóm đối chứng **R0** (cùng backbone, chỉ RGB) cho E6 | Chỉ so A0–A3 với FGR-Net | Tách đóng góp của backbone khỏi đóng góp của không gian màu. Kết quả: phần lớn cải thiện đến từ backbone | `e6_vs_R0_bootstrap.csv` |

- **Rủi ro còn lại đến Final:**
  1. Vấn đáp về Git và PR: điểm yếu C2, B3.
  2. Notebook gốc chọn τ của E5a không có trong repo; chỉ có đường kiểm chứng lại (`E8`: 698, E7: 707).
  3. Đóng góp của 20233774 trên repo chỉ có từ 28/12.
  4. Đổi tên thư mục (`S.MANIFEST`) có thể ảnh hưởng PR #42.
  5. Chưa có kết quả `--online`.

---

## D. Quản lý dữ liệu nghiên cứu

### D1. Vòng đời dữ liệu

| Giai đoạn / lớp ngang | Nhóm đã làm gì | Bằng chứng | Khoảng trống |
|---|---|---|---|
| 1. Lập kế hoạch / DMP | Phụ lục FAIR/TRIPOD/PROBAST (25/10); datasheet (20/12); DMP đầu tiên là D2 của bài này | Phụ lục nộp kèm KT2; `src/04_Dataset/N03_Datasheet_EyeQ.md` | Không có DMP trước khi thu thập dữ liệu. Ngưỡng τ không được định nghĩa trước, dẫn tới lỗi D5 |
| 2. Thu thập | Dữ liệu thứ cấp, không thu thập mới. Nhãn tải từ GitHub HzFu/EyeQ; ảnh tải từ Kaggle bằng API | `ChuanBi_Data_v2.ipynb [cell 8, cell 12]` | Không ghi ngày tải và checksum của ảnh gốc |
| 3. Xử lý và làm sạch | Lọc 28,792 ảnh có nhãn; crop viền đen; resize 512; lưu JPEG q95; ghép CSV và thêm cột `split`, `cls` | `ChuanBi_Data_v2.ipynb [cell 12, 14, 18]` | Notebook tiền xử lý không có trong repo |
| 4. Chuẩn hóa | Không áp dụng chuẩn cấu trúc y tế nào (xem D2.3). Mã hóa nhãn 0/1/2 theo EyeQ | `eyeq_labels.csv` | Không có metadata thiết bị chụp |
| 5. Phân tích và tái lập | Chia tập tất định; seed 42; JSON kết quả; requirements ghim phiên bản | A2, A3 | Không có một lệnh tái lập; E1–E4 không có output |
| 6. FAIR và chia sẻ | Code + kết quả công khai trên GitHub; dữ liệu không phân phối lại mà chỉ để link | `.gitignore` chặn `*.zip`, `data/`; `EyeQ_dataset_link.txt` | Không có PID (DOI/Zenodo) cho code |
| 7. Lưu trữ và hủy an toàn | Dữ liệu dẫn xuất nằm trên Drive cá nhân của 20233761 | Drive `eyeq_dataset/` | **Chưa có kế hoạch hủy** sau học phần (D2.4) |
| Lớp ngang: quản trị | Không có người duyệt dữ liệu riêng; mọi quyết định do nhóm tự đưa ra | — | Không có nhật ký quyết định dữ liệu trước KT3 |
| Lớp ngang: bảo mật, riêng tư | `kaggle.json` không commit (`.gitignore`); token Kaggle trong notebook là giá trị giữ chỗ | `.gitignore`; `ChuanBi_Data_v2.ipynb [cell 6]` `TOKEN = "PASTE_YOUR_TOKEN_HERE"` | Thư mục Drive chia sẻ bằng link; chưa rà lại danh sách người có quyền |
| Lớp ngang: pháp lý, đạo đức | Giấy phép CC BY-NC-SA 4.0, chỉ dùng phi thương mại; không cần phê duyệt đạo đức cho phân tích thứ cấp trong học phần | Datasheet `:65, :105–108` | Giấy phép DRIMDB chưa ghi |
| Lớp ngang: Data Steward | Chưa phân công trước KT3. Từ KT3: 20233768 (vai trò Data & Preprocess ở KT2) | — | Không có kiểm tra định kỳ |

### D2. DMP rút gọn (≤ 2 trang)

1. **Loại dữ liệu.**
   - *Thô:* 28,792 ảnh JPEG đáy mắt màu của EyePACS (Kaggle *Diabetic Retinopathy Detection*, `train.zip.001–005`, khoảng 35 GB); 2 CSV nhãn của EyeQ (`Label_EyeQ_train.csv` 12,543 dòng, `Label_EyeQ_test.csv` 16,249 dòng); DRIMDB trên Kaggle, 651 ảnh.
   - *Dẫn xuất:*
     - `eyeq_512.zip`: ảnh đã crop và resize 512×512 RGB JPEG q95, 1,429,124,412 B.
     - `eyeq_labels.csv`: 28,792 dòng × 5 cột, 908,020 B.
     - `drimdb.zip`.
     - Trọng số `fgrnet_e1_best.pth`: 113,727,154 B. Thêm checkpoint của E5b và E6 trên Drive.
     - Logit val/test và `e7_features_{train,val,test}.npz` (26 đặc trưng).
     - File kết quả JSON/CSV trong `src/03_Code/`, mỗi file < 5 KB.
2. **Công cụ, phần mềm, mã nguồn.** Google Colab (GPU L4/A100), Python (phiên bản chưa ghi), các gói ghim trong `requirements.txt` (torch 2.15.0, torchvision 0.29.2, scikit-learn 1.9.1, opencv 5.0.0.93, pandas 3.0.5, …). Kaggle CLI 2.2.5 để tải dữ liệu. Mở được ảnh bằng mọi thư viện đọc JPEG; CSV là UTF-8. Code: 8 notebook trong `src/03_Code/`.
3. **Chuẩn dữ liệu.** Không áp dụng — ảnh JPEG đã khử định danh, không kèm metadata lâm sàng, nên DICOM, HL7 FHIR, LOINC hay SNOMED CT đều không có gì để ánh xạ. Nhãn chất lượng theo lược đồ 3 mức của EyeQ (Fu et al., 2019, DOI `10.1007/978-3-030-32239-7_6`). `DR_grade` theo thang 0–4 của cuộc thi EyePACS, nhưng không dùng. *Hệ quả:* không liên thông được với hệ thống PACS/EHR. Muốn ghép thêm metadata (máy chụp, tuổi) thì phải có nguồn khác.
4. **Bảo tồn, kho lưu trữ, thời hạn.**
   - *Thô:* không lưu lại, tải lại từ nguồn (HzFu/EyeQ commit fbe4618b4d797aa515438b5e7206109df93ded1e, sha256 `34f39f89…b9480` cho train và `209135bb…47b3` cho test; Kaggle).
   - *Dẫn xuất:* Drive `MyDrive/eyeq_dataset/` của 20233761, có checksum ở D4. Drive không cấp PID và chỉ giữ phiên bản file trong 30 ngày.
   - *Code và kết quả:* GitHub, công khai vĩnh viễn, định danh bằng commit SHA. Chưa có DOI; dự kiến tạo GitHub Release + Zenodo sau Final.
   - *Chia sẻ công khai:* code, JSON/CSV kết quả, datasheet. *Không chia sẻ:* ảnh, zip, checkpoint (giấy phép CC BY-NC-SA cho phép chia sẻ lại có điều kiện, nhưng điều khoản Kaggle hạn chế phân phối lại ảnh; `.gitignore` chặn `*.zip *.pth *.npz`).
   - *Sau học phần:* giữ `eyeq_labels.csv` và JSON kết quả; xóa `eyeq_512.zip`, `drimdb.zip`, `*.npz` và checkpoint khỏi Drive trong vòng 30 ngày sau khi có điểm, rồi ghi ngày xóa vào README. Không có DUA vì đây không phải dữ liệu cần cấp quyền kiểu MIMIC.
5. **Truy cập, tái sử dụng, quyền riêng tư.**
   - *Căn cứ:* EyeQ theo CC BY-NC-SA 4.0 (README của HzFu/EyeQ, mục License), chỉ dùng phi thương mại; ảnh EyePACS theo điều khoản cuộc thi Kaggle (đã chấp nhận Rules để tải, xem `ChuanBi_Data_v2.ipynb [cell 7]`).
   - *Khử định danh:* tên ảnh chỉ gồm số ID và phía mắt (`10009_left.jpeg`); CSV không có cột nhân khẩu.
   - *Rủi ro tái định danh đặc thù của ảnh đáy mắt:*
     - (a) Mạch máu võng mạc là đặc điểm sinh trắc học, có thể dùng để nhận diện nếu có ảnh khác của cùng người.
     - (b) EXIF trong JPEG gốc. Bị loại bỏ vì `PIL.Image.save(..., quality=95)` không ghi lại EXIF (`ChuanBi_Data_v2.ipynb [cell 14]`). Chưa kiểm bằng `exiftool` trên ảnh thật.
     - (c) Chữ hoặc dấu thời gian in trên ảnh. **Chưa kiểm tra.**
     - (d) ID số của EyePACS chỉ liên kết được với dữ liệu khác của chính EyePACS.
   - *Biện pháp:* không phân phối lại ảnh; không đưa ảnh vào công cụ AI trực tuyến; Grad-CAM chỉ công bố ảnh ghép thu nhỏ trong bài báo.
6. **Giám sát thực hiện.** Data Steward: 20233768. Kiểm tra trước mỗi commit lớn:
   - (i) `validate_submission.py`;
   - (ii) `git ls-files | grep -E '\.(zip|pth|npz|json)$'` không được có file dữ liệu hay `kaggle.json`;
   - (iii) so sha256 của `eyeq_labels.csv` với D4.

   Bằng chứng của việc kiểm tra: chưa có; quy trình này bắt đầu áp dụng từ commit KT3.

### D3. Protocol – DMP – CRF và từ điển dữ liệu

| Vai trò | Tài liệu của nhóm (đường dẫn) |
|---|---|
| Protocol | KT1 (`bai_kiem_tra/kiem_tra_lan_1.pdf`) và phần Methodology của bài báo `report/N03_Fundus_IQA_IEEE.tex:144–318`; `report/N03_TRIPOD-AI_Checklist.md` |
| DMP | D2 của file này + `bai_kiem_tra/dmp.json`; `src/04_Dataset/N03_Datasheet_EyeQ.md` |
| CRF / bảng biến | `eyeq_labels.csv` (mỗi dòng một ảnh, giá trị đã có tại thời điểm gán nhãn) + từ điển dưới đây |

| Tên biến | Định nghĩa | Kiểu | Đơn vị | Miền giá trị / mã hóa | Có tại T0? | Nguồn (cột/thẻ gốc) | % thiếu |
|---|---|---|---|---|---|---|---|
| `image` | Tên file ảnh, khóa của mỗi mẫu | string | — | `<số>_{left,right}.jpeg`; 28,792 giá trị, 0 trùng | Có | Cột `image` trong `Label_EyeQ_*.csv` | 0% |
| `patient_id` | Mã bệnh nhân suy ra, dùng để chia tập | string | — | Phần số trước `_`; 20,662 giá trị | Có | Suy từ `image`: E1 [cell 3, dòng 29–31] | 0% |
| (phía mắt) | Mắt trái hay phải | — | — | `left` 14,252 / `right` 14,540 | Có | Hậu tố của `image` | 0% · **không dùng** |
| `quality` | **Kết cục**: chất lượng ảnh do chuyên gia gán | int | — | 0 = Good (16,818), 1 = Usable (6,434), 2 = Reject (5,540) | Không (gán sau khi chụp) | Cột `quality` | 0% |
| `cls` | Nhãn chữ của `quality` | string | — | Good/Usable/Reject | Không | `ChuanBi_Data_v2.ipynb [cell 12, dòng 6]` | 0% · chỉ dùng đặt tên thư mục |
| `split` | Tập chính thức của EyeQ | string | — | `train` 12,543 / `test` 16,249 | Không áp dụng — metadata | Tên file CSV nguồn | 0% |
| `DR_grade` | Độ bệnh võng mạc đái tháo đường | int | — | 0–4 (20,601 / 2,309 / 4,453 / 781 / 648) | **Không** (có sau chẩn đoán) | Cột `DR_grade` | 0% · **bị loại khỏi X**: E1 [cell 4, dòng 5] |
| `path` | Đường dẫn ảnh sau giải nén | string | — | — | Có | E1 [cell 4, dòng 9] | 0% (0 dòng không tìm thấy ảnh) |
| Điểm ảnh (X của E1–E6) | Ảnh RGB | uint8 → float | cường độ 0–255, sau đó chuẩn hóa ImageNet | 512×512, resize 480 (E1) hoặc 512 (E7) | Có | JPEG EyePACS đã crop | 0% |
| `fundus_area_frac` (E7) | Tỷ lệ diện tích đĩa thị trường (pixel max > 15) | float | tỷ lệ 0–1 | ≥ 0.05 hoặc thay bằng cả khung | Có | E7 [cell 5, dòng 29–30, 60] | 0% (assert, E7 [cell 5, dòng 89–90]) |
| `L_mean`, `L_std`, `L_p05`, `L_p50`, `L_p95` (E7) | Độ sáng LAB L trong đĩa | float | 0–255 (thang OpenCV) | — | Có | E7 [cell 5, dòng 4, 61] | 0% |
| `dark_frac`, `bright_frac` (E7) | Tỷ lệ pixel L < 30 hoặc L > 235 | float | tỷ lệ 0–1 | — | Có | E7 [cell 5, dòng 7, 62] | 0% |
| `R_mean`, `G_mean`, `B_mean`, `G_std`, `sat_mean`, `colorfulness` (E7) | Cân bằng màu, độ bão hòa HSV | float | 0–255 | — | Có | E7 [cell 5, dòng 6, 12, 63–64] | 0% |
| `michelson_contrast`, `L_entropy`, `L_skew` (E7) | Tương phản (p95−p05)/(p95+p05+1), entropy histogram, độ lệch | float | không thứ nguyên; entropy tính bằng bit | — | Có | E7 [cell 5, dòng 8, 13, 65] | 0% |
| `log_laplacian_var`, `grad_mean`, `hp_std`, `log_hf_energy_ratio`, `edge_density` (E7) | Độ nét | float | log; 0–255; tỷ lệ | — | Có | E7 [cell 5, dòng 9, 12–13, 66–70] | 0% |
| `illum_cv`, `center_periph_ratio` (E7) | Độ đồng đều chiếu sáng | float | tỷ lệ | — | Có | E7 [cell 5, dòng 10, 67] | 0% |
| `vessel_blackhat_mean`, `vessel_frac` (E7) | Mức hiện rõ của mạch máu (black-hat kênh G) | float | 0–255; tỷ lệ | ngưỡng > 8 | Có | E7 [cell 5, dòng 11, 68] | 0% |
| DRIMDB `label` | Nhãn ngoại vi good/bad | string | — | Good 376 / Bad 275 (gộp thư mục `bad`, `poor`; bỏ `outlier`) | Không | Tên thư mục: `ChuanBi_Data_v2.ipynb [cell 21]` | 0% |

% thiếu tính bằng `pandas.isna().mean()` trên hai CSV nguồn tại commit fbe4618b: 0.0 cho mọi cột.

### D4. Truy vết nguồn gốc

- **Sơ đồ luồng số lượng (n bệnh nhân / n ảnh):**

  ```text
  HzFu/EyeQ CSV (fbe4618b): 20,662 BN / 28,792 ảnh  (G 16,818 · U 6,434 · R 5,540)
    │  khớp ảnh EyePACS: 0 dòng không có ảnh (E1 [cell 4, dòng 11–13]); 0 ảnh trùng tên
    ├── split = test  → 12,048 BN / 16,249 ảnh  (G 8,471 · U 4,558 · R 3,220) = TEST
    └── split = train →  8,614 BN / 12,543 ảnh
          │  loại BN có mặt ở cả train và test: 0 (E1 [cell 4, dòng 29–32])
          │  GroupShuffleSplit 10% BN, seed 42 (E1 [cell 4, dòng 35–38])
          ├── TRAIN 7,752 BN / 11,281 ảnh (G 7,480 · U 1,694 · R 2,107)
          └── VAL     862 BN /  1,262 ảnh (G   867 · U   182 · R   213)
  DRIMDB (Kaggle, subhajournal): 651 ảnh (376 good / 275 bad); không có mã bệnh nhân
  ```

  Khớp với KT2 B1 (11,281 / 1,262 / 16,249 ảnh; 7,752 / 862 / 12,048 BN) và với EDA M1 (28,792 ảnh). KT1 Câu 3.1 cũng ghi 28.792 ảnh. Số BN 8,614 = 7,752 + 862 được tính lại từ CSV nguồn ngày 28/12.
- **Phiên bản + checksum (so với KT2 C1):** KT2 C1 **không ghi phiên bản hay checksum nào**, nên đây là lần đầu dữ liệu được định danh:
  - `Label_EyeQ_train.csv`: sha256 `34f39f8923f62a13fcaeccef7e5da7ec607b45805e7736042fa274b2731b9480`
  - `Label_EyeQ_test.csv`: sha256 `209135bb0dff2d6203c445ee010cbdcb925edb5338a040dc6ae62c06649047b3`. Cả hai lấy từ commit fbe4618b, đây là lần sửa cuối của thư mục `data/` (15/11/2019), nên nguồn không đổi trong suốt học kỳ.
  - `eyeq_labels.csv` trên Drive (04/10/2026): sha256 `fd4add14c49a7ca3dd5ddfc0718cd209f0e3ee41da94ce9187020b17a1fd4eb9`, MD5 `e62617ce61ffe407e74b09c141d36171`. File này **trùng từng byte** với bản dựng lại từ hai CSV nguồn bằng đúng code của `ChuanBi_Data_v2.ipynb [cell 12, cell 18]` (kiểm ngày 28/12 bằng `cmp`).
  - `eyeq_512.zip`: 1,429,124,412 B, sha256 `d9218edd9f03839b373205918d95481147175eb5f95dc0b818d028230d2304f9`, MD5 `40e8cac742aa5bc846a7f5a4e9a7b1ea` (lấy từ metadata Google Drive ngày 28/12/2026).
  - `drimdb.zip`: chưa tính checksum.

| Quyết định làm sạch | Số mẫu bị ảnh hưởng | file:dòng | Lý do |
|---|---|---|---|
| Chỉ giữ ảnh có nhãn EyeQ trong số ảnh EyePACS đã tải | Ảnh EyePACS train (35,126 ảnh theo ma trận y văn, dòng Pérez 2020) → 28,792 ảnh có nhãn EyeQ | `ChuanBi_Data_v2.ipynb [cell 14]` (`index.get(r['image'])`) | EyeQ là tập con đã gán nhãn chất lượng. |
| Crop viền đen theo ngưỡng tổng RGB > 20 | Toàn bộ 28,792 ảnh | `ChuanBi_Data_v2.ipynb [cell 14, crop_and_resize]` | Bỏ nền đen để kích thước đĩa thị trường đồng nhất giữa các ảnh. Rủi ro: ảnh Reject quá tối có thể bị crop sai |
| Resize 512×512 (bilinear), JPEG q95 | 28,792 ảnh | như trên | Giảm dung lượng (từ khoảng 35 GB xuống 1.43 GB). **Có thể làm mất thông tin độ nét**, mà độ nét lại là dấu hiệu chính của lớp Reject |
| `dropna(subset=['path'])` | 0 dòng | E1 [cell 4, dòng 13] | Bảo vệ khi thiếu ảnh |
| Loại BN trùng giữa train và test | 0 BN | E1 [cell 4, dòng 29–32] | Chống rò rỉ |
| Bỏ cột `DR_grade` | 28,792 dòng | E1 [cell 4, dòng 5] | Không có tại T0 |
| DRIMDB: bỏ thư mục `outlier`, gộp `bad` + `poor` | 651 ảnh còn lại | `ChuanBi_Data_v2.ipynb [cell 21]` | Ảnh outlier không phải ảnh đáy mắt |
| Gộp nhãn | Không áp dụng — giữ nguyên 3 lớp; external dùng {Usable, Good} làm gradable | `e4_results.json` | — |

### D5. Lỗi thượng nguồn

- **Lỗi:** ngưỡng quyết định τ của cổng Reject (E5a) được chọn bằng cách quét trên **tập test**. Kết quả: báo cáo τ = 0.30 (leak 569, −46%) và τ = 0.40 (leak 783, −26%) như kết quả chính. Đây là rò rỉ thông tin từ tập test vào bước chọn mô hình.
- **Phát hiện ở đâu, khi nào:** khi rà soát bài báo và slide để chuẩn bị trả lời góp ý của GV, khoảng 17–20/12. Dấu vết: E5a trên Drive tạo ngày 21/11 (`e5_threshold_results.json`, trường `chosen.tau` = 0.3); bản sửa có quy tắc chọn trên val nằm ở commit `ba0a7d601f788ef3573340cda61d60745784c374` (20/12 18:31).
- **Gốc ở giai đoạn:** (1) Lập kế hoạch / DMP. Protocol của KT1 và KT2 định nghĩa metric (leak) nhưng **không định nghĩa trước quy tắc chọn ngưỡng và tập dùng để chọn**. Notebook E5 tự nhiên quét thẳng trên tập đang báo cáo. Lỗi được phát hiện ở giai đoạn (5) Phân tích, khoảng 4 tuần sau khi phát sinh.
- **Chi phí sửa:**
  - Commit: `ba0a7d60` (JSON + đổi tên notebook thành *illustrative*), `f2c14572` (tex), `5410978e` (slide), `e4c2f66f`, `643eaec8` (README).
  - Kết quả bị thay đổi: leak −46% → **−34%** (699); độ nhạy Reject 0.823 → **0.783**; macro-F1 0.810 → 0.818; Usable bị chặn 570.
  - Tài liệu phải sửa: bài báo (`tab:sweep`, `tex:407–437`), slide, README, file Q&A bảo vệ.
  - Giờ công: nhóm không ghi lại, nên không ước lượng ở đây.
  - Hệ quả còn lại: code chọn τ trên val của E5a gốc không được commit, nên bước chọn τ chỉ kiểm chứng gián tiếp được: áp T = 0.831 và τ = 0.37 lên logit chạy lại cho leak 698 (E8), còn fit lại T trên val cho 707 (E7).
- **Mục DMP lẽ ra đã chặn:** D2.2/D2.6. Nếu DMP và Protocol yêu cầu (i) ghi trước mọi bước "fit" (ngưỡng, T, siêu tham số) kèm tập được dùng, và (ii) Data Steward kiểm tra rằng tập test chỉ được mở một lần, thì lỗi đã bị chặn ngay trước khi chạy. Nay quy tắc này được cố định ở `RECALL_TARGET = 0.80` (E6 [cell 2, dòng 28]) và mô tả trong bài báo (`tex:269–274`).

---

## E. Tổng hợp và tự thẩm định

### E1. Chuỗi lập luận

| Câu hỏi (KT1) | Gap | Phương pháp | Kết quả (metric chính, 95% CI) | Hạn chế |
|---|---|---|---|---|
| Có thể chặn ảnh Reject trước mô hình chẩn đoán mà không chặn quá nhiều ảnh dùng được không? | G1 rò rỉ | Chia theo bệnh nhân + assert | Baseline trung thực: macro-F1 0.812 [0.805–0.819], độ nhạy Reject 0.673 [0.656–0.690]\* | Train ít hơn 1,262 ảnh so với tập train chính thức |
| | G2 hiệu chỉnh | Temperature scaling trên val | ECE 0.0297 → 0.0114 | Không chuyển giao sang DRIMDB (ECE 0.266) |
| | G4 Reject lọt cổng | Ngưỡng bất đối xứng τ = 0.37 chọn trên val (E5a) | Leak 1,052 → 699 (−34%); độ nhạy Reject 0.783 [0.768–0.799]\*; Usable bị chặn 268 → 570 | 1 checkpoint; code chọn τ gốc không có trong repo (kiểm lại bằng E8: 698) |
| | Đối chứng | E7 hồi quy logistic qua cùng cổng | Độ nhạy 0.793 [0.779–0.807]†; so với E5a: leak −40 [−86; +8], không có ý nghĩa | Đặc trưng thủ công |
| | Bổ sung | E6-A1 (1 seed) | Leak 423; độ nhạy 0.869 [0.857–0.880]†; so với R0: leak −105 [−138; −72] | 1 seed; phần lớn cải thiện đến từ backbone |
| | G3 external | DRIMDB | AUC 0.663 [0.623–0.703]; độ nhạy (bad) 0.796 | Thành phần gói DRIMDB không rõ |

\* Bootstrap 2,000 lần theo bệnh nhân, seed 42: `src/03_Code/e8_results.json`.

† CI Wilson, `statsmodels.stats.proportion.proportion_confint(k, 3220, method='wilson')` với k = số ảnh Reject bị chặn đúng. CI này bỏ qua tương quan giữa hai mắt của cùng bệnh nhân.

- **Kết quả có trả lời câu hỏi lâm sàng ở KT1 không:** **trả lời được một phần.**
  - Trong cùng phân phối (EyeQ test), cổng hiệu chỉnh và ngưỡng bất đối xứng giảm có ý nghĩa số ảnh Reject lọt qua, đổi lại tăng số ảnh Usable bị chặn khoảng 300.
  - Tuy vậy, khoảng 22% ảnh Reject (699/3,220) vẫn lọt cổng, chủ yếu sang lớp Usable (620 ảnh). Đây vẫn là mức chưa an toàn để dùng không giám sát.
  - Kết quả external trên một máy chụp khác (AUC 0.663) cho thấy chưa thể triển khai. E7 cho thấy giá trị chính của dự án nằm ở **giao thức đánh giá**, không nằm ở kiến trúc FGR-Net.

### E2. PROBAST+AI lần 2

| Miền | Nguy cơ ở KT2 | Nguy cơ hiện nay | Lý do thay đổi | Bằng chứng |
|---|---|---|---|---|
| Người tham gia và nguồn dữ liệu | Vừa | **Cao** (với mục đích triển khai) | External cho thấy chuyển miền lớn; dữ liệu một nguồn, không có metadata thiết bị | `e4_results.json` (ECE 0.266, AUC 0.663) |
| Biến dự báo | Thấp | **Vừa** | ColorJitter ở E1 thay đổi chính các thuộc tính chất lượng; resize xuống 512/480 làm mất thông tin độ nét | E1 [cell 5, dòng 8]; D4 |
| Kết cục | Vừa | Vừa (không đổi) | Nhãn Usable chủ quan; không biết quy trình gán nhãn (bao nhiêu người chấm, độ đồng thuận) | `e1_results.json` (781 ảnh U→G) |
| Phân tích | Thấp hơn baseline | **Vừa** | Lỗi chọn τ trên test đã được sửa. CI theo bệnh nhân cho độ nhạy Reject đã có (E8). Còn lại: notebook chọn τ gốc không có trong repo; E6 chỉ 1 seed | A3; D5; `e8_results.json` |

### E3. Ba điểm yếu lớn nhất

| # | Điểm yếu | Bằng chứng | Ảnh hưởng tới kết luận | Sửa trước Final? |
|---|---|---|---|---|
| 1 | Không chuyển giao sang máy chụp khác | DRIMDB AUC 0.663, ECE 0.266 (`e4_results.json`) | Mọi kết luận chỉ đúng trong phân phối EyePACS; không thể khẳng định cổng an toàn khi triển khai | **Không** — cần dữ liệu mới. Đã nêu trong phần hạn chế |
| 2 | Bước chọn τ của kết quả chính không có code gốc trong repo; E1–E4 không có output | `e5a_tau037_val_selected.json` (trường `source`: dựng lại từ slide); check `F.NOTEBOOK_EXEC` | Con số cuối kiểm lại được (E8: 698 so với 699), nhưng người ngoài phải tin nhóm về việc τ = 0.37 được chọn trên val. E7 [cell 8] chọn lại trên val cũng ra 0.37, nên rủi ro thấp | **Có** — commit bản E1–E5a có output từ Drive |
| 3 | Quản lý dự án và review yếu: PR nội bộ và nhánh gd6, gd7 chỉ có từ 28/12, chưa có bằng chứng review chéo; 18.9% commit đúng quy ước; notebook tiền xử lý nằm ngoài repo | C2, B3, A1 | Không ảnh hưởng tới số liệu, nhưng làm giảm khả năng truy vết và kiểm chứng độc lập | **Một phần** — đã đưa Grad-CAM vào repo qua 2 PR (B3); còn notebook tiền xử lý. Lịch sử commit không thể sửa lại |

---

## F. Khai báo dùng AI

| Công cụ | Dùng cho phần nào | Nhóm đã kiểm chứng lại bằng cách nào |
|---|---|---|
| Claude (Anthropic, claude.ai) | Dựng khung KT3: thu thập bằng chứng từ ba repo (`git log`, `shortlog`, đếm commit), chạy `validate_submission.py` và `review_project.py`, trích file:dòng trong notebook, tính sha256 và dựng lại `eyeq_labels.csv`, viết và chạy `E8_reject_ci_prauc.py`, tính Wilson CI, soạn nháp các bảng | Kiểm bằng máy: mọi con số chính so với JSON/CSV trong `src/03_Code/`; E8 chạy lại từ logit; checksum so bằng `cmp`; thư mục qua `validate_submission.py`. Nhóm chưa kiểm tay lại toàn bộ từng dòng file:dòng. Không đưa ảnh hay dữ liệu bệnh nhân vào công cụ, chỉ đưa code, CSV nhãn công khai và kết quả tổng hợp |
| Claude | `dmp.json` (maDMP theo RDA DMP Common Standard v1.3) | Kiểm bằng JSON Schema chính thức (lệnh trong README) |
| Claude | Các phần trước đó (notebook E5–E7, bài báo, slide, datasheet, TRIPOD) | Đã khai ở `docs/ai_disclosure_log.md` và `tex:600` |
