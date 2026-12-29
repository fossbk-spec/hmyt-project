# Bài kiểm tra lần 3 — n20 — eeg_mental_workload

- Fork [Anhthoa110206/hmyt-project](https://github.com/Anhthoa110206/hmyt-project). Nhánh nộp là `gd7-ieee-paper`.
- Phân công ban đầu (xem thực tế ở C3) — 202414870 phụ trách kỹ thuật, 202414866 thiết kế thực nghiệm và y văn, 202414852 tài liệu và tiến độ.
- SHA nộp KT2 `2c1db9e1c47fe003adeee94eb1768bc36c637fde`. KT1 là bản đánh máy từ bài giấy do nhóm xác nhận, chưa có link Drive bản nộp gốc.
- Bản tổng hợp ngày 27/12/2026. Mã nguồn và kết quả cũ đối chiếu tại `38e2685e22c09eec23f4489659b0a6e432d537ae` từ thư mục `submissions/eeg_mental_workload_n20/`. Tệp kiểm tra bổ sung ở `report/evidence/`. Tên Add-on theo notebook N20_manual_targets do nhóm cung cấp riêng, chưa xác nhận đã push.

## 0. Nối Bài kiểm tra 1 và 2

### 0.1. Truy vết cam kết

| Cam kết | Nguồn | Nội dung đã cam kết | Hiện trạng | Bằng chứng |
|---|---|---|---|---|
| Bài toán | KT1 Q1.1 | Phân loại có giám sát Low (0) và High (1) ở người trưởng thành lái xe mô phỏng bằng đặc trưng phổ EEG | STEW có 48 người, 96 bản ghi nghỉ và SIMKAP. Driving + N-back chỉ có P01 với 6 trial. Chưa xác nhận được hiệu năng trên người lái mới. | outputs/summary.md:3–6, notebook Add-on 03 và 06 |
| Metric và FP/FN | KT1 Q1.2, KT2 A3 G2 và B1 | Ưu tiên Recall High vì FN bỏ sót tải cao. FP gây cảnh báo thừa. | Ngưỡng 0,5, Recall High 0,8216 [0,765–0,871] ở KT2. Có 534 FN và 702 FP theo báo cáo. AUC đo khả năng xếp hạng. | results/b1_results_with_ci.csv:4, results/run_info.json, slide 17 |
| G1 – người chưa gặp | KT1 Q2.2 G1–G2, KT2 A3 G1 | Kiểm soát trùng người giữa tập học và kiểm tra | 8 fold, 6 người kiểm tra mỗi fold. Kiểm tra bổ sung LOSO trên 48 người cho AUC gộp 0,8974. | src/evaluate_extended.py:63–71, folds.csv, subjects.csv |
| G2 – đối chứng, Recall và hiệu chuẩn | KT2 A3 G2 | So với mức ngẫu nhiên và đánh giá xác suất | Dummy BA 0,500. LR 84 biến có Brier 0,1434, slope 0,5637. Xác suất quá tự tin, chưa dùng làm điểm nguy cơ. | results/b1_results_with_ci.csv:2–4, slide 18 |
| G3 – đóng góp của theta | KT2 A3 G3 | Kiểm tra vai trò theta khi dự đoán người chưa gặp | 35/48 người tăng theta trán. Khi bỏ toàn bộ theta, AUC giảm 0,0508 ở KT2. Thử nghiệm bỏ cả dải chưa tách riêng đóng góp của vùng trán. | outputs/13_paired_subject_tests.csv:2, results/b2_ablation.csv:5 |
| G4 – khả năng áp dụng khi lái xe | KT2 A3 G4 | Bổ sung dữ liệu ngoài STEW | Đã thu 6 EDF. Mô hình 24 biến học trên STEW có AUC 0,2131 trên P01 ở lần chạy thăm dò. Cả 6 khoảng đều chưa được xác nhận thời gian. | Notebook Add-on 03, 11 và 14 |
| Baseline | KT1 Q2.2, KT2 B1 | Dummy và Logistic Regression đơn giản | Dummy prior AUC 0,4862, LR 4 biến 0,6495, LR 84 biến 0,8877 theo KT2. | results/b1_results_with_ci.csv:2–4 |
| Chia tập và chuẩn hóa | KT1 Q4.2 | Giữ mỗi người trong một tập ở từng fold, chỉ fit trên Train | Dùng GroupKFold thay cho StratifiedGroupKFold đã nêu ở KT1. Có assert tách người và scaler trong pipeline. Chưa thấy ghi lý do đổi bộ chia. | src/evaluate_extended.py:46,66–69 |
| PROBAST – người tham gia | KT2 C3 | Mô tả mẫu STEW và bổ sung điều kiện gần ứng dụng | Đã mô tả quần thể và bổ sung 1 ca lái mô phỏng. Khả năng áp dụng rộng còn hạn chế. | report/datasheet_stew.md, Word mục III.G |
| PROBAST – biến dự báo | KT2 C3 | Giữ ablation kênh nhiễu, xem xét ICA hoặc hồi quy EOG | Đã bỏ thử 6 kênh, ΔAUC −0,0298. Chưa thấy ICA/EOG trong pipeline chính. | results/b2_ablation.csv:9, src/stew_pipeline.py:111–120 |
| PROBAST – kết cục | KT2 C3 | Dùng nhãn theo điều kiện thay vì suy nhãn từ EEG | STEW dùng điều kiện. EDF gán theo lịch 0–2–2–0–0–2. Marker thủ công chưa đủ xác nhận đồng bộ. | Notebook B1, Add-on 03, 13–16 |
| PROBAST – phân tích | KT2 C3 và B4 | Hiệu chuẩn lại trong CV, xem xét điều chuẩn mạnh hơn, LOSO và đánh giá ngoài | Đã chạy thêm LOSO và thống kê từng người. LR vẫn dùng C=1. Chưa xác nhận hiệu chuẩn lại, tối ưu ngưỡng hay kiểm định ngoài trên nhiều người. | check_stew.py, subjects.csv, slide 18, notebook Add-on 11 |

### 0.2. Sổ thay đổi và đính chính

| # | Thay đổi / đính chính | So với | Lý do | Bằng chứng |
|---|---|---|---|---|
| 1 | Giữ Recall High làm chỉ số ưu tiên về bỏ sót. Báo cáo ROC-AUC song song. | KT1 Q1.2 và KT2 A3 so với tiêu đề cột B1 | AUC không xác định số FN ở ngưỡng 0,5. SVM có Recall 0,8466 cao hơn LR 0,8216. | results/b1_results_with_ci.csv:4,6 |
| 2 | Giữ bốn gap KT2 trong truy vết. Xem tính nhất quán giữa nhiệm vụ là câu hỏi mở rộng của G4. | KT2 A3, Word phần Related Work, slide 12 | Word nhóm lại thành ba vấn đề về chia tập, đánh giá và tái lập. Slide nhấn mạnh chuyển nhiệm vụ. | report/kiem_tra_lan_2.md:47–50, slide 12 |
| 3 | Chưa đủ bằng chứng về lợi ích của bỏ beta, chỉ dùng theta hoặc thêm tỷ số. | KT2 B2, slide 19 | CI của AUC đơn lẻ không kiểm định ΔAUC. Ba CI ghép cặp ở lần chạy bổ sung đều chứa 0. Không suy ra tương đương. | paired_delta.csv:4–5,9 |
| 4 | Chỉ diễn giải xác suất là đầu ra mô hình. Giữ AUC theo bản ghi 0,9505 làm kết quả phụ. | KT2 B1, B5 | Slope 0,5637. Mỗi người có hai bản ghi, lấy trung bình xác suất các cửa sổ cho từng người và điều kiện. | src/evaluate_extended.py:144–146, results/b1_results_with_ci.csv:4 |
| 5 | Tách các phiên bản Phase 2 như bảng bên dưới. | KT2 G4, Word bảng V, slide 25–26 | Khác số kênh, thời gian, phép chia và nguồn huấn luyện. Slide vẫn ghi đang chờ phân tích, trong khi notebook đã có kết quả sơ bộ. | src/analyze_lab_phase2.py:29–45,87–103, Add-on 02–06,11 |
| 6 | Bổ sung đối chiếu từ bảng đặc trưng chuẩn của STEW. | KT2 B1 | Cùng checksum không đảm bảo cùng cách gán fold. Chưa đủ dữ liệu để kết luận nguyên nhân lệch với B1. | report/datasheet_stew.md:32, scores.csv, folds.csv |
| 7 | Cập nhật bằng chứng toàn văn cho Lim và Holm khi lập KT3. | KT2 A2 dòng 04 và 05 | Nay đã có PDF. Lim dùng 36 người học và 9 người kiểm tra cho bài toán ba mức. Holm có 20 người ở điều kiện thay đổi yêu cầu và 16 ở điều kiện thời gian thức. | PDF 04 trang 4, 7 và PDF 05 trang 2 |

| 8 | Khôi phục tên nhánh gốc gd5-proposed-model ở bản sao KT2. | KT2 dòng 3 | Tệp ở bản tháng 12 đã sửa duy nhất dòng này để ghi tên nhánh mới. Bản KT3 bảo toàn tệp ngày 14/11. | SHA 2c1db9e và 38e2685, README.md trong thư mục này |

## A. Pipeline end-to-end và tái lập

### A1. Bản đồ pipeline

```mermaid
flowchart TD
 A["STEW · 96 bản ghi"] --> B["Lọc 1–40 Hz và chia cửa sổ"]
 B --> C["Loại nhiễu và tính Welch PSD"]
 C --> D["84 đặc trưng · 6.198 cửa sổ"]
 D --> E["Tách người theo 8 fold"]
 E --> F["Dummy và LR 4 biến"]
 E --> G["LR 84 biến và mô hình so sánh"]
 F --> H["Dự đoán ngoài mẫu và CI"]
 G --> H
 H --> I["Bảng I, II và phân tích lỗi"]
 A --> J["4 kênh chung · 24 biến"]
 K["6 EDF của P01"] --> J
 J --> L["Kiểm tra trong P01 và chuyển từ STEW"]
```

| Bước | Mã | Đầu vào | Đầu ra | Nhánh hoặc phiên bản | Phụ trách theo KT2 |
|---|---|---|---|---|---|
| Kiểm tra | src/stew_pipeline.py:66–110 | STEW Dataset.zip | results/pipeline/01_recordings_inspect.csv | gd5, 2c1db9e | 202414870 |
| Lọc và chọn cửa sổ | src/stew_pipeline.py:111–120 | 96 TXT | 6.198 cửa sổ giữ trong bộ nhớ | 38e2685 | 202414870 |
| Welch | src/stew_pipeline.py:131–152 | 512 mẫu/kênh | 02_features_all_epochs.csv, SHA-256 ở D4 | 38e2685 | 202414870 |
| Phân loại | src/evaluate_extended.py:46–71,130–156 | 4 hoặc 84 biến | results/b1_results_with_ci.csv, Bảng I | 38e2685 | 202414870 |
| Ablation và lỗi | src/evaluate_extended.py:173–185 | Cùng người trên các cấu hình | results/b2_ablation.csv, Bảng II và slide 17 về FN/FP | 38e2685 | 202414870 |
| Giải thích | Notebook A4, ô 20 | 84 biến, 8 fold | Permutation importance, abs_alpha_F8 đứng đầu theo điểm giảm BA trung bình | Notebook ngoài ZIP | Phần kỹ thuật 202414870 |
| Thăm dò | Notebook Add-on 02–11 | 6 EDF và STEW | AUC trong người và chuyển nhiệm vụ, xem D5 | Notebook ngoài ZIP | Thiết kế 202414866, kỹ thuật 202414870 theo phân công |

### A2. Điểm kiểm soát

| Bước | Dữ liệu sử dụng | Bằng chứng |
|---|---|---|
| Trừ trung bình, lọc hai chiều và ngưỡng nhiễu | Riêng mỗi bản ghi, gồm cả tín hiệu sau cửa sổ. Không dùng nhãn chọn ngưỡng. | src/stew_pipeline.py:111–120 |
| Tính phổ và chọn nhóm biến | Công thức và nhóm kênh định trước, không xếp hạng trên tập kiểm tra để chọn biến cho LR | src/stew_pipeline.py:131–151, src/evaluate_extended.py:49–61 |
| StandardScaler và LR | Fit lại trên Train trong mỗi fold, đưa Test qua pipeline đã fit | src/evaluate_extended.py:46,66–69 |
| Mô hình khác | SVM và KNN có scaler trong pipeline. RF và Dummy học từ Train. SVC probability=True có hiệu chỉnh nội bộ không được chứng minh tách theo người. | src/evaluate_extended.py:130–136 |
| Imputer, encoder học từ dữ liệu, SMOTE, augmentation, tuning | Không áp dụng cho LR 84 biến. Tập đặc trưng hoàn chỉnh, C=1, ngưỡng 0,5 đặt trước. | src/evaluate_extended.py:46,88 và results/run_info.json |
| Calibration và giải thích | Đánh giá sau dự đoán ngoài mẫu. Chưa dùng hệ số 0,56 để sửa xác suất trên cùng tập kiểm tra. | src/evaluate_extended.py:74–98, slide 18 |

`assert set(g[tr]).isdisjoint(g[te])` tại src/evaluate_extended.py:67. Mỗi fold chỉ gồm Train và Test. Không có Validation độc lập. P01 dùng assert tách trial ở Add-on 06. 

**T0** là lúc đã có đủ bản ghi cho phân tích ngoại tuyến. Khi đó đã có tín hiệu, kênh, tần số, cửa sổ và các biến phổ. Mã người chỉ dùng chia nhóm. Nhãn điều kiện và tự đánh giá không thuộc X. Chưa triển khai cảnh báo tức thời ở cuối từng cửa sổ 4 giây.

### A3. Tái lập

Từ thư mục nhóm, đặt dữ liệu gốc đúng tên và dùng môi trường riêng cho pipeline gốc.

```bash
python -m pip install -r requirements.txt
python src/stew_pipeline.py --data "STEW Dataset.zip" --out results/pipeline
python src/evaluate_extended.py --features results/pipeline/02_features_all_epochs.csv --out results
```

Lần đối chiếu 27/12 dùng bảng đặc trưng đã xuất. Lệnh ở thư mục nhóm sau khi đặt gói kiểm tra vào report/evidence, trong môi trường riêng với Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 và scikit-learn 1.8.0. Seed 42. Xem requirements.txt và run.txt trong evidence. Chưa có log phần cứng, thời lượng toàn pipeline hay SHA của một lần chạy từ clone sạch.

```bash
python -m pip install -r report/evidence/requirements.txt
python report/evidence/check_stew.py results/pipeline/02_features_all_epochs.csv
```

| Nguồn STEW, LR 84 biến | AUC | Recall High | Balanced Accuracy | FN / FP |
|---|---:|---:|---:|---:|
| KT2 B1, Word và slide 16–17 | 0,8877 | 0,8216 | 0,8013 | 534 / 702 |
| Tái kiểm tra từ đặc trưng, gộp dự đoán ngoài mẫu của 8 fold | 0,8870 | 0,8223 | 0,8029 | 532 / 694 |
| LOSO bổ sung, gộp dự đoán ngoài mẫu của 48 lượt | 0,8974 | 0,8326 | 0,8151 | 501 / 649 |

Cả 8 giá trị accuracy từng fold khi chạy lại khớp bảng outputs/09_folds_Logistic_Regression.csv đến 5 chữ số thập phân. Gộp đếm trên các fold cho 2.461 TP và 2.511 TN, khác slide 17. Vì thế chỉ giải thích bằng trung bình fold và gộp dự đoán là chưa đủ. Cần lưu mã người từng fold và dự đoán ngoài mẫu của đúng bản B1 để truy nguyên. Chưa chạy từ bản clone sạch với tín hiệu thô.



Đối chiếu riêng nhánh EDF từ 6 bản ghi gốc đến AUC nội bộ tại D5, dùng `report/evidence/check_pilot.py`.

## B. Review

### B1. Review tự động

Bản ZIP tại SHA `38e2685e22c09eec23f4489659b0a6e432d537ae`, kiểm tra ngày 26/12/2026 trước khi ghép hồ sơ. Validator báo [PASSED]. Review M4 online có 20 đạt, 5 cảnh báo, 2 lỗi, 5 mục cần giảng viên đánh giá và 4 không áp dụng. Đây là kiểm tra tĩnh. Lần review tại SHA nộp mới chưa có.

```bash
python scripts/validate_submission.py submissions/eeg_mental_workload_n20
python scripts/review_project.py submissions/eeg_mental_workload_n20 --milestone m4 --online
```

| Mốc | Tiêu chí rubric | Điểm | Dự báo (tự động) | ✅ | ⚠️ | ❌ | 👤 |
|---|---|:---:|---|:---:|:---:|:---:|:---:|
| M0 | Cấu trúc & thông tin bài nộp | — | 🟡 Dấu hiệu mức Đạt (70–89%) | 3 | 1 | 0 | 0 |
| M1 | Tính cấp thiết & phát biểu bài toán | 4 | 🟢 Dấu hiệu mức Xuất sắc (≥ 90%) | 1 | 0 | 0 | 0 |
| M1 | Khảo sát y văn (Related Works) | 4 | 🟢 Dấu hiệu mức Xuất sắc (≥ 90%) | 2 | 0 | 0 | 0 |
| M1 | Thẩm định & khám phá dữ liệu (EDA) | 5 | 🟢 Dấu hiệu mức Xuất sắc (≥ 90%) | 1 | 0 | 0 | 0 |
| M1 | Kỷ luật Git & báo cáo tuần | 2 | 👤 GV đánh giá | 0 | 0 | 0 | 1 |
| M2 | Quy tắc thép chống rò rỉ (Zero-Leakage) | 8 | 🟡 Dấu hiệu mức Đạt (70–89%) | 3 | 1 | 0 | 0 |
| M2 | Kỹ thuật tiền xử lý đặc thù y sinh | 5 | 🟢 Dấu hiệu mức Xuất sắc (≥ 90%) | 1 | 0 | 0 | 0 |
| M2 | Mô hình Baseline đối chứng | 5 | 🟢 Dấu hiệu mức Xuất sắc (≥ 90%) | 1 | 0 | 0 | 0 |
| M2 | Quy trình Pull Request & Review | 2 | 👤 GV đánh giá | 0 | 0 | 0 | 1 |
| M3 | Tính sáng tạo & hợp lý của mô hình | 10 | 👤 GV đánh giá | 0 | 0 | 0 | 1 |
| M3 | Nghiên cứu loại bỏ (Ablation Study) | 8 | 🟢 Dấu hiệu mức Xuất sắc (≥ 90%) | 1 | 0 | 0 | 0 |
| M3 | Kỹ thuật huấn luyện & chống quá khớp | 4 | 🟡 Dấu hiệu mức Đạt (70–89%) | 0 | 1 | 0 | 0 |
| M3 | Theo dõi huấn luyện (MLOps Tracking) | 3 | 🟡 Dấu hiệu mức Đạt (70–89%) | 0 | 1 | 0 | 0 |
| M4 | Hệ thống đa độ đo y tế & khoảng tin cậy | 6 | 🟡 Dấu hiệu mức Đạt (70–89%) | 2 | 1 | 0 | 0 |
| M4 | Khả năng giải thích y khoa (XAI) | 6 | 🔴 Nguy cơ < 70% | 0 | 0 | 1 | 1 |
| M4 | Phân tích lỗi sai (Error Analysis) | 3 | 🟢 Dấu hiệu mức Xuất sắc (≥ 90%) | 1 | 0 | 0 | 0 |

### B2. Xử lý từng phát hiện

Cột phụ trách là đầu mối đề xuất theo nhiệm vụ. Các thay đổi bổ sung nằm ở da5ea07 và 7807da5.

| Mã | Mức | Bằng chứng | Đánh giá | Hành động | Phụ trách | Kiểm tra lại |
|---|---|---|---|---|---|---|
| S.MANIFEST | ⚠️ | submission.json:2–4 | Khác mã nhom20 và hậu tố n20. Công cụ cũng gán đề tài custom vào dữ liệu bảng. | Đối chiếu mã lớp trước khi đổi để giữ đường dẫn KT2. Báo rõ đầu vào là EEG. | 202414870 | Chưa đóng |
| M2.LEAK_FIT | ⚠️ | src/evaluate_extended.py:46,66–69, src/analyze_lab_phase2.py:88–92 | Cảnh báo chưa xác nhận rò rỉ. LR fit trong từng fold. | Kiểm tra thủ công scaler trong 2 script và assert tách nhóm. Phân biệt với xử lý ngoại tuyến ở A2. | 202414870 | Assert qua trên bảng đặc trưng, cần kiểm tra notebook khi tích hợp |
| M3.REGULARIZATION | ⚠️ | src/evaluate_extended.py:46 | Có C=1, thiếu đường cong học | So sánh Train và Validation theo số người trên tập phát triển | 202414870 | Chưa có learning curve |
| M3.TRACKING | ⚠️ | results/run_info.json:2–6 | Đã có log cấu hình, thiếu dashboard | Lưu SHA, phiên bản, fold và log chạy kèm kết quả | 202414870 | Bổ sung run.txt và folds.csv tại da5ea07 |
| M4.METRICS | ⚠️ | results/b1_results_with_ci.csv:1 | Thiếu PR-AUC ở B1 | Tính diện tích hình thang trên đường Precision–Recall, High là dương | 202414870 | ci.csv:7 cho 0,8743 [0,8305–0,9162] ở lần kiểm tra mới |
| M4.XAI | ❌ | results/b2_ablation.csv:1–10, notebook A4 | Repo thiếu module mà công cụ kiểm tra. Ablation cho biết đóng góp theo nhóm biến. | Bổ sung permutation importance trên fold kiểm tra và giải thích dự đoán sai. Phân biệt tầm quan trọng dự đoán với tác động nhân quả. | 202414870 | Đã thêm SHAP tại 7807da5, xem dưới bảng |
| I.CITATION_INTEGRITY | ❌ | report/references.bib:214–221, KT2 C1:128 | Crossref không tìm thấy DOI dataset, một bài JMLR ghi không có DOI | Feedback N20 trên [Issue 20](https://github.com/fossbk-spec/hmyt-project/issues/20) xác nhận DOI 10.21227/44r8-ya50 phân giải được. Giữ DOI, kiểm tra bản JMLR bằng nguồn xuất bản. | 202414866 | Thiếu xác minh độc lập mục JMLR |

**Bổ sung M4.XAI ngày 27/12.** [SHAP trên STEW](../xai/README.md) giải thích 3 TP, 2 FP và 2 FN trên 7 người khác nhau. [Mã](../xai/check_xai.py) dùng nền huấn luyện của từng fold. [Bảng](../xai/shap_cases.csv) lưu 84 đóng góp mỗi ca. Alpha F8 kéo điểm lên trong FP4 và xuống trong FN6–7. Chưa loại trừ nhiễu mắt hoặc ảnh hưởng của bản thân nhiệm vụ. Review M4 offline trên bản ghép ngày 27/12 đạt M4.XAI, tổng 22 đạt, 5 cảnh báo, 0 lỗi, 5 chờ giảng viên, 4 không áp dụng. M4.XAI_CASES cần giảng viên đánh giá. Phân tích trong PR #2 tại 7807da5. Bảng C2 ghi trạng thái trước khi ghép hồ sơ.

### B3. Review nội bộ

| PR | Tác giả | Reviewer | Nội dung | Commit sửa | Bài học |
|---|---|---|---|---|---|
| [#1](https://github.com/Anhthoa110206/hmyt-project/pull/1) · gd6 → gd7 | Anhthoa110206 | Chờ review | da5ea07 · 11 tệp trong report/evidence/ về STEW và EDF | Chưa có | Chưa có kết luận review |
| [#2](https://github.com/Anhthoa110206/hmyt-project/pull/2) · gd6-evaluation-xai-review → gd6-evaluation-xai | Anhthoa110206 | Chờ review | 7807da5 · 4 tệp trong report/xai/ về SHAP và phân tích lỗi | Chưa có | Chưa có kết luận review |

Theo ảnh ngày 27/12, ở thời điểm chụp cả hai PR trên fork đều đang mở và hiển thị “No reviews”. PR #2 dùng nhánh phụ của gd6. Chưa xác nhận nhánh phụ đáp ứng tiêu chí giữa các giai đoạn. Chưa có minh chứng nhận xét dẫn đến commit sửa. PR #34 của kho lớp không tính vào bảng này.

### B4. Biomedical Reproducibility Checklist

| Mục | Kết quả | Bằng chứng | Kế hoạch |
|---|---|---|---|
| Nguồn, quyền và định danh | Chưa | report/datasheet_stew.md:29–33, src/analyze_lab_phase2.py:1 | Rà soát tên trong header EDF, metadata và tài liệu trước khi công khai |
| Chia nhóm và assert | Đạt cho STEW | src/evaluate_extended.py:66–69 | Giữ folds.csv |
| Fit trên Train | Đạt cho LR | src/evaluate_extended.py:46,68 | Giữ scaler trong pipeline |
| Seed | Đạt cho lần kiểm tra | src/evaluate_extended.py:41, check_stew.py seed 42 | Giữ ánh xạ fold |
| Phiên bản và lệnh | Chưa | README.md:155–167, evidence/requirements.txt | Đo thời gian chạy từ clone sạch |
| Sens, Spec, F1, ROC-AUC, PR-AUC với CI | Đạt cho LR chạy bổ sung | evidence/ci.csv:2–7 | Không gắn CI mới cho KT2 |
| XAI và phân tích lỗi | Chưa | Notebook A4, slide 17 | PR #2 có report/xai/ tại 7807da5. Chờ kiểm tra trên commit nộp |
| Truy vết số liệu | Chưa | A3, results/b1_results_with_ci.csv:4 | Lưu OOF gốc để giải thích lệch FN/FP |
| Trích dẫn | Chưa | B2 I.CITATION_INTEGRITY | Rà soát JMLR và nguồn dataset |
| Khai báo AI | Chưa | KT2 D và KT3 F | Cập nhật docs/ai_disclosure_log.md trên fork |

### B5. Y văn

Bản Word EEG_review có 5 bài và 5 cột, chưa đủ căn cứ coi đây là ma trận KT1 đã nộp. So với bản này, KT2 A2 giữ Lim và Chikhi, thêm mã 02, 03, 05–13. Phạm vi mở rộng sang lái xe, chia tập và khả năng tái lập. Raufi, Alhothali và Ahonen vắng trong A2, chưa có nhật ký lý do loại từng bài. Mã 03 chỉ phù hợp làm ví dụ quá khớp do DEAP đo cảm xúc. Bảng bổ sung 8 trường không thay thế bản gốc KT1. DOI kiểm tra online ở B2.

Chọn ba mã từ 13 bài bằng Python `import random` và `random.Random(20).sample(range(1,14),3)`. Số trang tính từ đầu PDF.

| Mã | Số liệu KT2 | Vị trí | Đối chiếu |
|---|---|---|---|
| 12 | Tăng 3–8% | Zhou, DOI 10.1109/TNSRE.2022.3140456, tr. 1, 10 | Khớp, bài toán chuyển nhiệm vụ |
| 11 | Accuracy 94% | Islam, DOI 10.3390/brainsci10080551, tr. 17 Bảng 8 và tr. 19 | Khớp cho sự kiện. RF dùng EEG phân loại tải đạt 88% ở Bảng 7 tr. 16 |
| 03 | TCN 72,9% | Walther, DOI 10.3389/fninf.2023.1067095, tr. 11 Bảng 4, tr. 12 | Khớp số dẫn từ Yang và Liu (2019), không phải kết quả tự huấn luyện của Walther |

Safari (10.1038/s41598-024-59652-w, Bảng 5 tr. 11) đạt accuracy 89,53% với kết nối dDTF và SVM. Nhóm đạt accuracy 4.962/6.198 = 80,1% ở báo cáo gốc. Cùng STEW nhưng chưa rõ 7 fold của Safari có tách người và chọn đặc trưng bên trong fold hay không. Không dùng hai số để xếp hạng mô hình.

## C. Quản lý dự án

### C1. Kế hoạch và thực tế

Các mốc dưới đây thuộc năm 2026. Trạng thái trong B4 là bằng chứng tại thời điểm viết, không đủ để suy ra ngày hoàn tất.

| Việc | Phụ trách | Mốc | Hạn | Ngày xong | Bằng chứng | Độ lệch |
|---|---|---|---|---|---|---|
| Download and inspect STEW | 202414870 | M3 | 2026-11-09 | Có bằng chứng trước hoặc tại KT2, thiếu ngày chính xác | KT2 B4 dòng 99 · Done — `results/pipeline/01_recordings_inspect.csv` | Chưa tính được do thiếu ngày hoàn tất |
| Preprocessing + Welch features + EDA | 202414870 | M3 | 2026-11-10 | Có bằng chứng trước hoặc tại KT2, thiếu ngày chính xác | KT2 B4 dòng 100 · Done — `src/stew_pipeline.py`, `results/pipeline/03_descriptive_stats.csv` | Chưa tính được do thiếu ngày hoàn tất |
| Baseline + proposed model, subject-level CV | 202414870 | M3 | 2026-11-10 | Có bằng chứng trước hoặc tại KT2, thiếu ngày chính xác | KT2 B4 dòng 101 · Done — `results/b1_results_with_ci.csv` | Chưa tính được do thiếu ngày hoàn tất |
| Ablation | 202414870 | M3 | 2026-11-11 | Có bằng chứng trước hoặc tại KT2, thiếu ngày chính xác | KT2 B4 dòng 102 · Done — `results/b2_ablation.csv` | Chưa tính được do thiếu ngày hoàn tất |
| Literature matrix ≥ 10 papers + search log | 202414866 | M3 | 2026-11-12 | Chưa xác nhận ngày hoàn tất | KT2 B4 dòng 103 · In progress — 13 papers listed (A2), summaries being merged | Chưa tính được do thiếu ngày hoàn tất |
| Citation and DOI check | 202414866 | M3 | 2026-11-13 | Chưa xác nhận ngày hoàn tất | KT2 B4 dòng 104 · In progress | Chưa tính được do thiếu ngày hoàn tất |
| Timeline, risk and AI-use slides | 202414852 | M3 | 2026-11-12 | Có bằng chứng trước hoặc tại KT2, thiếu ngày chính xác | KT2 B4 dòng 105 · Done — team slides (Drive) | Chưa tính được do thiếu ngày hoàn tất |
| PROBAST+AI of #10 with page numbers | 202414870 | M3 | 2026-11-13 | Chưa xác nhận ngày hoàn tất | KT2 B4 dòng 106 · In progress — A4 | Chưa tính được do thiếu ngày hoàn tất |
| Recalibration (calibration slope 0.56) and per-subject performance | 202414870 | M4 | 2026-11-24 | Chưa xác nhận ngày hoàn tất | KT2 B4 dòng 107 · Not started | Chưa tính được do thiếu ngày hoàn tất |
| Leave-one-subject-out check; threshold choice for recall High | 202414870 | M4 | 2026-11-24 | Chưa xác nhận ngày hoàn tất | KT2 B4 dòng 108 · Not started | Chưa tính được do thiếu ngày hoàn tất |
| Full TRIPOD+AI checklist (Not yet / Partly items) | 202414852 | M4 | 2026-11-24 | Chưa xác nhận ngày hoàn tất | KT2 B4 dòng 109 · In progress — `report/tripod_ai_checklist.md` | Chưa tính được do thiếu ngày hoàn tất |
| Phase 2 recording protocol (if approved) | All | Final | 2026-12-08 | Chưa xác nhận ngày hoàn tất | KT2 B4 dòng 110 · Not started | Chưa tính được do thiếu ngày hoàn tất |
| Final report, slides, PR | All | Final | 2026-12-15 | Chưa xác nhận ngày hoàn tất | KT2 B4 dòng 111 · Not started | Chưa tính được do thiếu ngày hoàn tất |
| Ghi 6 EDF | Nhóm | Phase 2 | Mốc 08/12 chỉ dành cho protocol | 09/12 | Word III.G, Add-on 13 | Không so trực tiếp hai loại mốc |
| Audit và so sánh STEW–EDF | Nhóm | Bổ sung | Ngoài B4 | Có output ngày 22–23/12, chưa xác nhận đồng bộ | Notebook Add-on 11,14 | Không có hạn riêng |
| LOSO, PR-AUC và CI ghép cặp | Kiểm tra hỗ trợ bằng AI | M4 | LOSO 24/11 | Chạy bổ sung 27/12 | evidence/ci.csv và paired_delta.csv | Lần kiểm tra này sau 33 ngày, chưa xác định ngày chạy đầu tiên của nhóm |

### C2. Kỷ luật Git

Ảnh ngày 27/12 sau commit 7807da5 cho thấy 5 nhánh. Nhánh phụ hiển thị 35 commit, đi trước main của lớp 19 và sau 1. Các số sau đây cho nhánh dự án EEG_Mental_Workload_N20 lấy từ ảnh trước khi mở hai PR. So với main của fork, nhánh dự án đi trước 17 commit, sau 0. So với main của lớp, nhánh dự án đi trước 17 và sau 1. Lịch sử 33 commit có cả lịch sử kế thừa.

| Nhánh | Tình trạng | SHA |
|---|---|---|
| gd1 | Không hiện trên ảnh | Chưa xác định |
| gd2 | Không hiện trên ảnh | Chưa xác định |
| gd3 | Không hiện trên ảnh | Chưa xác định |
| gd4 | Không hiện trên ảnh | Chưa xác định |
| gd5-proposed-model | Đã đổi tên theo bản 38e2685, KT2 dòng 3 | SHA nộp 2c1db9e1c47fe003adeee94eb1768bc36c637fde, chưa xác minh đầu nhánh lúc đổi tên |
| gd6-evaluation-xai | Có | da5ea07d6020329489811dcdb5eb1b28412bec26 |
| gd6-evaluation-xai-review | Nhánh phụ của gd6, PR #2 | 7807da57fd5529627c2d47905ac4181c0adbf0c4 |
| gd7-ieee-paper | Có, tạo từ gd6 trước da5ea07 | 38e2685e22c09eec23f4489659b0a6e432d537ae (trước khi ghép hồ sơ) |
| EEG_Mental_Workload_N20 | Có | 38e2685e22c09eec23f4489659b0a6e432d537ae |
| main | Mặc định | 19b932436f49f9195a13c0a85b8b367480e2657d |

**Thống kê trước khi ghép hồ sơ, ngày 27/12/2026.** Chỉ xét các commit chạm vào thư mục nhóm. Nguồn là kết quả Git trên máy nhóm sau khi fetch. Các nhánh có chung lịch sử nên không cộng số commit của ba hàng. SHA trong bảng trên là mốc đo, SHA nộp được xác nhận riêng trong comment của nhóm.

| Nhánh | Đúng quy ước / tổng | Tỷ lệ | Tác giả hạng 1 | Tác giả hạng 2 | Minh chứng ở thời điểm đo |
|---|---:|---:|---:|---:|---|
| gd7-ieee-paper | 8/17 | 47,06% | 11 | 6 | Chưa có README của evidence và xai |
| gd6-evaluation-xai | 9/18 | 50,00% | 12 | 6 | Có evidence/README.md |
| gd6-evaluation-xai-review | 10/19 | 52,63% | 13 | 6 | Có cả evidence/README.md và xai/README.md |

Trên mỗi nhánh có 9 tiêu đề chưa khớp mẫu. Hai commit bổ sung da5ea07 và 7807da5 dùng feat(n20). Thứ hạng là thứ tự theo số commit trong git shortlog -sn của từng nhánh. Chưa đủ căn cứ gán hai tên tác giả Git cho hai thành viên riêng biệt hoặc quy đổi thành phần trăm công việc. Chưa xác minh số Issue báo cáo tuần và tổng số tuần yêu cầu. Kiểm tra KT2 bằng git show và cmp trả về KT2 identical.

Lệnh đối chiếu với từng mã commit trong bảng, thay REF bằng SHA cần xem.

```bash
git branch -r -v --no-abbrev
git shortlog -sn REF -- submissions/eeg_mental_workload_n20
git log --format=%s REF -- submissions/eeg_mental_workload_n20 | awk '{n++} /^[a-z]+\([^)]+\): .+/{k++} END{if(n) print k+0,n,100*k/n}'
```

### C3. Vai trò và đóng góp

| Vai trò CRediT dự kiến | MSSV | Sản phẩm | Nguồn | Đối chiếu ban đầu |
|---|---|---|---|---|
| Methodology | 202414866 | Thiết kế 0-back và 2-back | Phân công ban đầu, slide 23–24 | KT2 dòng 6 còn ghi y văn và trích dẫn |
| Software | 202414870 | Pipeline và mô hình | KT2 dòng 5, src/stew_pipeline.py | Giữ vai trò kỹ thuật |
| Formal analysis | 202414870 | Đánh giá và ablation | KT2 B4 dòng 101–102 | Phù hợp phân công kỹ thuật |
| Writing – original draft | 202414852 | Word và slide | Phân công ban đầu, KT2 dòng 7 | KT2 cụ thể hóa tiến độ, rủi ro, AI và tóm tắt y văn |

Bảng trên ghi kế hoạch ban đầu. Theo tự khai của 202414870, thành viên này thực hiện cả bốn vai trò trên, gồm thiết kế thí nghiệm, lập trình, phân tích, viết báo cáo và làm slide. Chưa có xác nhận độc lập về mức đóng góp của từng thành viên. Review chỉ tính khi có minh chứng trên fork.

### C4. Rủi ro và quyết định

| Rủi ro KT2 B5 | Quan sát | Ứng phó | Bằng chứng |
|---|---|---|---|
| Nhãn lẫn chuyển động | Loại 559 cửa sổ High và 347 Low | Thử bỏ 6 kênh nhạy nhiễu, còn nguy cơ nhiễu | KT2 B2, B5 |
| Quá tự tin | Slope 0,5637 | Chưa dùng làm xác suất nguy cơ, giữ kế hoạch hiệu chuẩn nội bộ | B1 và slide 18 |
| Mẫu nhỏ | 48 người, phụ thuộc giữa cửa sổ | Bootstrap theo người, LOSO bổ sung | evidence/ci.csv |
| Khác nhiệm vụ | AUC chuyển sang P01 chỉ 0,2131 | Gắn nhãn thăm dò, kiểm tra thời gian trước khi diễn giải | Add-on 11,14 |

| Mốc có bằng chứng | Quyết định | Phương án | Lý do | Bằng chứng |
|---|---|---|---|---|
| 13/10 | Tách người | Chia cửa sổ hoặc tách subject | Tránh học dấu hiệu cá nhân | KT1 Q4.2 |
| Đến 14/11 | LR đủ 84 biến | LR 4 biến hoặc 84 biến | So sánh thông tin theo vùng với từng kênh | KT2 B1 |
| Đến 14/11 | Đơn vị dự đoán 4 giây | Epoch hoặc bản ghi | Phù hợp nhận diện từng khoảng tải, bản ghi là phụ | KT2 B1, B5 và phản hồi 15/11 |
| 22–23/12 | Dùng 4 kênh chung | Giữ cả kênh sau hoặc chỉ kênh qua QC | Bảo đảm cùng bộ biến ở hai nguồn | Notebook Add-on 02,06 |

Rủi ro còn lại trước Final gồm lệch thời gian, nhãn không được xác minh độc lập, hiệu chuẩn yếu và thiếu lịch sử PR nội bộ.
## D. Quản lý dữ liệu nghiên cứu

### D1. Vòng đời dữ liệu

| Giai đoạn hoặc lớp ngang | Thực hiện | Bằng chứng | Khoảng trống |
|---|---|---|---|
| 1. Kế hoạch | Xác định High là dương và ưu tiên tránh FN | KT1 Q1.2 | DMP ở D2 lập sau thu thập |
| 2. Thu thập | 96 bản ghi STEW và 6 EDF | KT2 C1, Add-on 13 | Thiếu log đồng bộ |
| 3. Làm sạch | Loại cửa sổ nhiễu theo đỉnh–đỉnh | src/stew_pipeline.py:111–120 | Loại nhiều hơn ở High |
| 4. Chuẩn hóa | Nhánh đối chiếu đưa 4 kênh về 128 Hz | Add-on 02 | Đơn vị STEW chưa được nguồn xác nhận |
| 5. Phân tích | Welch, LR, đánh giá theo người | evidence/ci.csv | Chưa chạy lại từ tín hiệu gốc |
| 6. FAIR | DOI STEW và mã nguồn trên fork | report/datasheet_stew.md:29–33 | Thiếu liên kết các bản notebook |
| 7. Lưu trữ và hủy | Không commit EDF thô | src/analyze_lab_phase2.py:1 | Chưa có biên bản hủy |
| Quản trị | Đối chiếu SHA-256 bảng đặc trưng | D4, KT2 C1 | Thiếu checksum ZIP thô |
| Bảo mật | Dùng mã P01 trong phân tích | Add-on 03 | Thời điểm EDF có thể liên kết với người đo |
| Pháp lý và đạo đức | STEW có giấy phép theo datasheet, Word III.G ghi người tham gia tự nguyện | KT2 C1, Word III.G | Chưa xác nhận quyền công khai EDF |
| Data Steward | Đề xuất 202414870 theo vai trò FAIR | KT2 dòng 5 | Chưa có xác nhận và lịch sử kiểm tra định kỳ |

### D2. Kế hoạch quản lý dữ liệu rút gọn

1. **Loại dữ liệu.** STEW gồm 96 TXT, mỗi file 19.200 × 14, và ratings.txt. Bảng dẫn xuất 02_features_all_epochs.csv có 6.198 dòng, 10.941.269 byte. Nhánh pilot có 6 EDF và 63 marker thủ công. Sản phẩm gồm bảng đặc trưng, CSV kết quả, JSON và hình PNG. Chưa kiểm kê dung lượng hai nguồn thô và chưa thấy tệp trọng số LR được phát hành.
2. **Công cụ.** Pipeline gốc dùng Python và thư viện trong requirements.txt của nhóm. Lần đối chiếu từ CSV dùng môi trường A3 riêng. Đọc EDF theo src/read_edf.py của bản cũ hoặc notebook Add-on 01 của bản mới. Cần lưu phiên bản theo từng nguồn để tránh trộn đầu ra.
3. **Chuẩn.** Giữ nguyên TXT của STEW và EDF của thiết bị. Ghi Hz, giây, tên kênh, tham chiếu và nguồn nhãn. Dữ liệu dẫn xuất tổ chức dạng CSV. Chưa chuyển sang EEG-BIDS nên cần bảng ánh xạ riêng khi đổi thiết bị. Không áp dụng DICOM cho các bản ghi EEG này.
4. **Bảo tồn.** Giữ dữ liệu thô trong vùng truy cập hạn chế của nhóm. Dùng DOI và checksum cho STEW, lưu mã cùng log và kết quả tổng hợp theo SHA trên fork. Đề xuất rà soát quyền lưu EDF khi kết thúc học phần. Nếu không có căn cứ giữ tiếp thì xóa bản làm việc và bản sao theo thỏa thuận, ghi nhật ký. Thời hạn và vị trí lưu thực tế của EDF chưa xác minh.
5. **Truy cập.** Theo KT2 C1, STEW có DOI 10.21227/44r8-ya50, CC BY 4.0 và cần tài khoản IEEE để tải. Dẫn nguồn, nêu biến đổi. Riêng P01 chỉ dùng trong phạm vi đồng ý. Tên trong header, thời gian chính xác, tên file và lịch trial có thể nhận diện một người. Không đưa EDF hoặc log gốc lên repo. Kiểm tra cả output notebook và metadata trước khi chia sẻ.
6. **Giám sát.** Đề xuất 202414870 phụ trách kiểm tra mỗi lần xuất dữ liệu hoặc trước khi push. Đối chiếu checksum, số người, nhãn, tỷ lệ loại, trùng ID và dữ liệu định danh. Lưu kết quả vào Issue có người kiểm tra và SHA. Chưa có bằng chứng đây là quy trình định kỳ đã áp dụng.

### D3. Protocol, DMP và CRF

| Vai trò | Tài liệu |
|---|---|
| Protocol | Word mục III.G và slide 21–24 mô tả Driving, 0-back, 2-back và trình tự 6 trial |
| DMP | Mục D2 của kiem_tra_lan_3.md |
| CRF tương đương | results/pipeline/01_recordings_inspect.csv, results/lab_phase2/lab_recordings.csv và bảng C_LABELS tại Add-on 03 |

T0 của phân tích ngoại tuyến theo A2. Tỷ lệ thiếu tính trên dữ liệu đã có, tách khỏi độ tin cậy của nhãn. Chưa đo được tỷ lệ nào thì ghi rõ.

| Biến | Định nghĩa | Kiểu | Đơn vị | Miền / mã hóa | Tại T0 | Nguồn | Thiếu |
|---|---|---|---|---|---|---|---|
| subject | ID tách người | int | mã | 1–48 | Có, ngoài X | subXX, 02_features_all_epochs.csv | 0% |
| condition, label | Điều kiện và đích | str, int | lớp | lo=0, hi=1 | Biết theo thiết kế, ngoài X | tên TXT, cột label | 0% |
| samples, duration_s, channels | Kích thước STEW | số | mẫu, s, kênh | 19.200, 150, 14 | Có | 01_recordings_inspect.csv | 0% |
| nan_values | Số giá trị thiếu thô | int | giá trị | 0 | Có | 01_recordings_inspect.csv | 0% |
| FS, CHANNELS | Tần số và thứ tự điện cực | int, list | Hz, tên | 128 và 14 kênh theo datasheet dòng 11 | Có | src/stew_pipeline.py:45–55 | Hằng số |
| starts, keep | Mốc và cờ giữ epoch | int, bool | mẫu, cờ | bước 256, True nếu đạt | Có sau QC | src/stew_pipeline.py:115–120 | Không lưu từng cửa sổ trong CSV chính |
| epochs_kept, epochs_rejected | Số giữ và loại | int | cửa sổ | tổng 74 mỗi file | Có | 01_recordings_inspect.csv | 0% |
| abs_*, rel_* | log10 công suất và tỷ phần theo dải, kênh | float | log10 và tỷ phần | theta, alpha, beta × 14 × 2 | Có sau Welch | src/stew_pipeline.py:131–141 | 0% |
| ratio_*, reg_* | 3 tỷ số log và 4 biến vùng | float | log10 | 7 cột bổ sung | Có | src/stew_pipeline.py:143–151 | 0% |
| ratings | Mức tự đánh giá | int | điểm | 1–9 | Ngoài X | ratings.txt | 3/48 người |
| Recording_ID, Subject_ID, Trial_ID | Liên kết EDF với lượt | str | mã | 6 bản, P01, 1–6 | Có | C_LABELS Add-on 03 | 0/6 |
| Label | Nhãn theo lịch | int | lớp | 0-back=0, 2-back=1 | Theo lịch, ngoài X | Add-on 03 | 0/6, chờ xác minh |
| Start_s, End_s, Approved | Cắt khoảng và trạng thái | float, str | s, cờ | pilot +60 đến +170, NO | Ước tính | Add-on 03 | Có 6/6, chưa duyệt 6/6 |
| Trial_Zero_s | Mốc thực của game | float | s | cần log | Chưa xác minh | Add-on 14 | Chưa đồng bộ 6/6 |
| EDF_type, clock_start_s, clock_end_s | Kiểu EDF và biên bản ghi | str, float | loại, s | EDF+C hoặc EDF+D | Có | Add-on 01 | Đã kiểm 6/6, xem D5 |
| C_FS và kênh chung | Chuẩn hóa trước so sánh | số, danh sách | Hz, tên | 128, F7/F3/F4/F8 | Có | Add-on 02 | 4 kênh giữ |
| test_fold | Tập kiểm tra của mỗi người | int | mã | 0–7 | Chỉ đánh giá | evidence/folds.csv | 0/48 |

### D4. Truy vết số lượng

```mermaid
flowchart TD
 A["48 người · 96 bản ghi"] --> B["7.104 cửa sổ"]
 B --> C["Loại 347 Low và 559 High"]
 B --> D["6.198 giữ lại · 3.205 Low và 2.993 High"]
 D --> E["Mỗi fold 42 người Train và 6 người Test"]
 E --> F["6.198 dự đoán ngoài mẫu"]
```

STEW tải 09/11/2026, không có số phiên bản trong hồ sơ. SHA-256 của bảng đặc trưng là `8eaeecc5674a4997f8c56f268b7a12c215d48e8bc22a86b46816570ce24b5314`, khớp KT2 C1. Chưa có checksum ZIP thô. KT1 Q3.1 ghi 48 người, 14 kênh và 128 Hz nhưng không có cỡ mẫu sau QC. Số 6.198 khớp KT2 B1.

| Fold lần chạy bổ sung | Người Train | Epoch Train | Người Test | Epoch Test |
|---|---|---|---|---|
| 0 | 42 | 5426 | 6 | 772 |
| 1 | 42 | 5425 | 6 | 773 |
| 2 | 42 | 5421 | 6 | 777 |
| 3 | 42 | 5421 | 6 | 777 |
| 4 | 42 | 5424 | 6 | 774 |
| 5 | 42 | 5425 | 6 | 773 |
| 6 | 42 | 5422 | 6 | 776 |
| 7 | 42 | 5422 | 6 | 776 |

Không có tập validation riêng. Tổng số epoch Test của tám fold bằng 6.198. Số lượng được tính bằng ghép cột subject của bảng đặc trưng với evidence/folds.csv.

| Quyết định | Số mẫu ảnh hưởng | Vị trí | Lý do |
|---|---|---|---|
| Trừ trung bình, lọc 1–40 Hz | 96 bản ghi | src/stew_pipeline.py:111–114 | Hạn chế trôi nền và tín hiệu ngoài dải |
| Ngưỡng đỉnh–đỉnh 5 lần trung vị theo kênh | 906/7.104 cửa sổ | src/stew_pipeline.py:117–120 | Hạn chế nhiễu biên độ lớn |
| Chạy lại với 4 kênh chung | STEW loại 400/7.104, EDF loại 1/324 | Add-on 02,05 | So sánh cùng kênh, thay đổi tập cửa sổ đạt QC |
| Tự đánh giá tách khỏi nhãn | 3 người thiếu ratings vẫn có nhãn điều kiện | report/datasheet_stew.md:12 | Giữ 48 người cho phân loại |

### D5. Sai lệch thời gian ở dữ liệu tự thu

Đợt kiểm tra Add-on 13–16 ngày 23/12 cho thấy thời điểm ghi EDF và thời điểm bắt đầu nhiệm vụ chưa được ghép bằng log. Nguồn rủi ro ở giai đoạn thu thập. Gán khoảng sai có thể đưa thời gian chuẩn bị vào đặc trưng. Chưa biết số cửa sổ thực sự gán sai, thời gian sửa và số commit sửa. Chênh lệch giữa 414 và 323 không thể quy hết cho đồng bộ vì còn đổi kênh và QC. D2 mục 3 và 6 cần yêu cầu mốc chung, đối chiếu lịch từng trial và cờ duyệt trước khi công bố.

| Phép thử LR | Dữ liệu | Cách kiểm tra | ROC-AUC |
|---|---|---|---:|
| Word bảng V và script cũ | 6 kênh, 36 biến, 30–170 giây, 414 cửa sổ | Bỏ lần lượt 1 trial của P01, gộp dự đoán | 0,8392 |
| Notebook Add-on 06, nội bộ | 4 kênh F7/F3/F4/F8, 24 biến, 60–170 giây, 323 cửa sổ từ 324 ứng viên | Ba fold, mỗi fold giữ ra 1 trial Low và 1 High. Trung bình AUC ba fold. | 0,9516 |
| Notebook Add-on 11, chuyển nhiệm vụ | 6.704 cửa sổ STEW sau lọc trên 4 kênh, kiểm tra trên 323 cửa sổ P01 | Học toàn bộ trên STEW, áp dụng trực tiếp cho EDF, không fit lại trên P01 | 0,2131 |

Kết quả chuyển nhiệm vụ cho thấy thứ tự điểm dự đoán có xu hướng đảo so với nhãn hiện có. Chưa xác định nguyên nhân. Cần đối chiếu ánh xạ kênh, thứ tự trial, mã lớp, mốc bắt đầu và log kích thích. Không đảo nhãn để cải thiện AUC. Add-on 13 ghi nhận 63 marker. Add-on 14 chưa có log đồng bộ và Add-on 16 chưa xác nhận ghép cặp. Không kết luận khả năng cảnh báo thời gian thực hoặc hiệu quả trên người lái mới.


#### Kiểm tra lại 6 EDF ngày 27/12/2026

Cả 6 SHA-256 khớp bảng C_PROTOCOL_HASHES của Add-on 01 và thứ tự thời gian trên thiết bị. Mã P01 chỉ một người. Tên tệp, giờ tuyệt đối, mã băm và tín hiệu gốc được giữ riêng. Các nhãn dưới đây lấy theo lịch dự kiến, chưa được xác nhận bằng log game.

| Trial | N-back dự kiến | EDF | Số giây có mẫu | Marker Game 1 | Marker trong [60,170) s | Cửa sổ giữ / tạo |
|---|---:|---|---:|---:|---:|---:|
| 1 | 0 | EDF+D | 195 | 11 | 8 | 54/54 |
| 2 | 2 | EDF+C | 208 | 9 | 6 | 54/54 |
| 3 | 2 | EDF+C | 192 | 9 | 6 | 54/54 |
| 4 | 0 | EDF+C | 183 | 10 | 8 | 53/54 |
| 5 | 0 | EDF+C | 189 | 13 | 10 | 54/54 |
| 6 | 2 | EDF+C | 186 | 11 | 9 | 54/54 |
| Tổng | | | 1.153 | 63 | 47 | 323/324 |

Trial 1 có hai đoạn [0,191) và [196,6016 đến 200,6016) giây tính từ mẫu đầu. Khoảng ngắt 5,6016 giây nằm sau đoạn phân tích. Không nối hai đoạn. Cả 6 trial có đủ dữ liệu liên tục trong khoảng đã chọn. Marker chỉ dùng kiểm tra thời gian, chưa thể suy ra chính xác lúc game bắt đầu.

Bốn kênh F7, F3, F4, F8 được lấy mẫu ở 256 Hz, đưa về 128 Hz. Lọc 1–40 Hz trong đoạn đã chọn. Cửa sổ 4 giây, bước 2 giây. Quy tắc kiểm tra tín hiệu phẳng và biên độ đỉnh–đỉnh loại duy nhất cửa sổ [60,64) giây ở trial 4. Còn 161 cửa sổ Low và 162 High.

Với 24 đặc trưng phổ, chuẩn hóa trên tập học và Logistic Regression, AUC của từng cặp trial kiểm tra là 0,9733 (1 và 2), 0,9860 (4 và 3), 0,8954 (5 và 6). Trung bình không trọng số 0,9516 khớp Add-on 06. Cả ba fold cùng người nên chỉ đánh giá sự phân biệt giữa các lượt của P01. Chưa chạy lại phép chuyển từ STEW sang P01 trong lần kiểm tra này.

Từ thư mục nhóm, dùng môi trường trong `report/evidence/requirements.txt` và chạy `python report/evidence/check_pilot.py "<thư_mục_riêng_chứa_6_EDF>"`. Bản công khai sắp theo thời gian máy ghi, yêu cầu 6 tệp khác nhau. Đối chiếu mã băm riêng với Add-on 01 trước khi chạy. Xem [kết quả chạy](../evidence/pilot_run.txt) và [mã kiểm tra](../evidence/check_pilot.py).

## E. Tổng hợp và tự thẩm định

### E1. Chuỗi lập luận

| Câu hỏi KT1 | Gap | Phương pháp | Recall High và KTC 95% | Hạn chế |
|---|---|---|---|---|
| Có nhận diện được tải cao ở người chưa gặp? | G1, G2 | STEW, 8 fold theo người, LR 84 biến | KT2 B1 đạt 0,822 [0,765–0,871], LR 4 biến 0,562 [0,460–0,667] | Theo điều kiện nhiệm vụ, bỏ sót 534/2.993 cửa sổ High ở báo cáo gốc |
| Kết quả có bền theo cách tách người? | G1 | LOSO trên 48 người | 0,833 [0,781–0,879], evidence/ci.csv:9 | Cùng nguồn STEW, chưa kiểm định ngoài |
| Theta có đóng góp? | G3 | Bỏ theta trong phân tích bổ sung | Recall riêng chưa tổng hợp. ΔAUC −0,0490 [−0,0737, −0,0272], paired_delta.csv:7 | Phân tích phụ trên nhiều cấu hình |
| Mô hình có dùng được khi lái xe? | G4 | STEW sang P01, 24 biến | 0,309 ở ngưỡng 0,5, Add-on 11. Không có CI theo người với n=1. | Khoảng và nhãn chưa duyệt |

Nhóm trả lời được một phần câu hỏi KT1. Mô hình phân biệt hai điều kiện trong STEW ở người chưa tham gia huấn luyện. Chưa có căn cứ sử dụng để cảnh báo tài xế mới. Việc loại theta làm giảm AUC, nhưng không chứng minh theta là nguyên nhân của thay đổi tải nhận thức.

### E2. PROBAST+AI lần hai

| Miền | KT2 C3 | Hiện nay, tự đánh giá | Lý do và bằng chứng |
|---|---|---|---|
| Người tham gia | Thấp, lo ngại áp dụng cao | Giữ mức cũ cho STEW | Datasheet dòng 10–14. Mẫu nam tại một cơ sở, P01 không đại diện tài xế |
| Biến dự báo | Chưa rõ | Chưa rõ | KT2 B2 bỏ kênh nhạy nhiễu vẫn có AUC 0,858, không loại trừ tác động chuyển động |
| Kết cục | Thấp | Thấp với nhãn nhiệm vụ STEW, chưa rõ ở EDF | Nhãn STEW độc lập đặc trưng. Add-on 03 có 6 cờ NO |
| Phân tích | Cao | Cao | LOSO bổ sung nhưng slope 0,56, n=48 và chưa xác minh hiệu chuẩn lại, slide 18 |

### E3. Ba điểm yếu lớn nhất

| Điểm yếu | Bằng chứng | Ảnh hưởng | Xử lý trước Final |
|---|---|---|---|
| Điều kiện khác nhau cả vận động | 559 và 347 cửa sổ bị loại | Mô hình có thể nhận ra nhiệm vụ | Báo ablation kênh và giới hạn, chưa loại hết nhiễu |
| Xác suất quá cực đoan | Slope 0,5637 [0,458–0,702] | Không diễn giải điểm thành nguy cơ | Ghi hạn chế ngay, chỉ cập nhật nếu đã kiểm tra hiệu chuẩn trong CV |
| Chuyển nhiệm vụ chưa đáng tin | 1 người, 6 trial chưa duyệt, Add-on 11 | Không suy rộng sang lái xe | Kiểm tra log nếu có, không thể giải quyết giới hạn cỡ mẫu bằng thêm cửa sổ |

## F. Khai báo dùng AI

| Công cụ | Phạm vi | Cách kiểm chứng và phần còn thiếu |
|---|---|---|
| ChatGPT | Tổng hợp đáp án giấy, đối chiếu KT2, soạn 0–F | Nhóm xác nhận nội dung trả lời KT1. Đã so byte KT2 với ZIP tại SHA 2c1db9e. Nhóm cần rà lại bản nộp và lịch sử Git. |
| ChatGPT và Python | Hỗ trợ kiểm tra bảng đặc trưng, LOSO, PR-AUC và bootstrap ghép cặp | Chạy script độc lập, kiểm checksum, tách người, so accuracy 8 fold với CSV. Còn sai lệch B1 nêu ở A3, chưa tái lập STEW từ tín hiệu gốc. |
| ChatGPT | Đối chiếu y văn và trình bày B5 | Đã đối chiếu ba mục với PDF 12, 11, 03. Nhóm cần tự kiểm tra lại vị trí trích dẫn và danh mục trước khi nộp. |
| ChatGPT và Python | Kiểm tra EDF tại D5 | Đã so SHA-256 với Add-on 01, đếm marker, chạy lại QC và AUC. Nhóm cần đối chiếu mốc nhiệm vụ với log nếu có. |
| ChatGPT và Python | Phân tích SHAP cho STEW | Script xác minh tách người, AUC và tổng đóng góp trên 6.198 cửa sổ. Cần nhóm rà lại diễn giải từng ca. |
| ChatGPT | Cập nhật B3, C2 và viết lệnh thống kê | Đối chiếu ảnh PR #1 và #2. Số liệu lịch sử đầy đủ cần lấy từ Git trên fork. |
