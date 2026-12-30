| | |
|---|---|
| Đề tài | 3.3 (`te_nga_ddi_ai`) · dữ liệu: tabular · tiêu chuẩn 15 tuần |
| Nhóm | `nhom15` · 1 thành viên |
| Rubric | [Rubric 100 điểm — 4 Milestone + Chung kết (15 tuần)](https://fossbk-spec.github.io/hmyt-book/du_an_mon_hoc) · mốc đánh giá: **FINAL** (tích lũy từ M1) |
| Đã quét | 5 file: 0 .py, 0 notebook, 2 tài liệu báo cáo, 0 mục .bib |
| Công cụ | `review_project.py` v1.0.0 · 2026-12-27 · offline (thêm `--online` để xác minh DOI) |

## 1. Tóm tắt

✅ 15 đạt · ⚠️ 10 cần cải thiện · ❌ 10 chưa đạt · 👤 6 cần GV đánh giá · ➖ 8 không áp dụng

| Mốc | Tiêu chí rubric | Điểm | Dự báo (tự động) | ✅ | ⚠️ | ❌ | 👤 |
|---|---|:---:|---|:---:|:---:|:---:|:---:|
| M0 | Cấu trúc & thông tin bài nộp | — | 🟡 Dấu hiệu mức Đạt (70–89%) | 2 | 2 | 0 | 0 |
| M1 | Tính cấp thiết & phát biểu bài toán | 4 | 🟢 Dấu hiệu mức Xuất sắc (≥ 90%) | 1 | 0 | 0 | 0 |
| M1 | Khảo sát y văn (Related Works) | 4 | 🟢 Dấu hiệu mức Xuất sắc (≥ 90%) | 2 | 0 | 0 | 0 |
| M1 | Thẩm định & khám phá dữ liệu (EDA) | 5 | 🔴 Nguy cơ < 70% | 0 | 0 | 1 | 0 |
| M1 | Kỷ luật Git & báo cáo tuần | 2 | 👤 GV đánh giá | 0 | 0 | 0 | 1 |
| M2 | Quy tắc thép chống rò rỉ (Zero-Leakage) | 8 | 🔴 Nguy cơ < 70% | 1 | 1 | 1 | 0 |
| M2 | Kỹ thuật tiền xử lý đặc thù y sinh | 5 | 🔴 Nguy cơ < 70% | 0 | 0 | 1 | 0 |
| M2 | Mô hình Baseline đối chứng | 5 | 🔴 Nguy cơ < 70% | 0 | 0 | 1 | 0 |
| M2 | Quy trình Pull Request & Review | 2 | 👤 GV đánh giá | 0 | 0 | 0 | 1 |
| M3 | Tính sáng tạo & hợp lý của mô hình | 10 | 👤 GV đánh giá | 0 | 0 | 0 | 1 |
| M3 | Nghiên cứu loại bỏ (Ablation Study) | 8 | 🟡 Dấu hiệu mức Đạt (70–89%) | 0 | 1 | 0 | 0 |
| M3 | Kỹ thuật huấn luyện & chống quá khớp | 4 | 🔴 Nguy cơ < 70% | 0 | 0 | 1 | 0 |
| M3 | Theo dõi huấn luyện (MLOps Tracking) | 3 | 🔴 Nguy cơ < 70% | 0 | 0 | 1 | 0 |
| M4 | Hệ thống đa độ đo y tế & khoảng tin cậy | 6 | 🟡 Dấu hiệu mức Đạt (70–89%) | 1 | 2 | 0 | 0 |
| M4 | Khả năng giải thích y khoa (XAI) | 6 | 🔴 Nguy cơ < 70% | 0 | 0 | 1 | 1 |
| M4 | Phân tích lỗi sai (Error Analysis) | 3 | 🟡 Dấu hiệu mức Đạt (70–89%) | 0 | 1 | 0 | 0 |
| FINAL | Chất lượng bài báo IEEE | 8 | 🔴 Nguy cơ < 70% | 2 | 2 | 1 | 0 |
| FINAL | Tính tái lập của mã nguồn | 6 | 🔴 Nguy cơ < 70% | 3 | 0 | 1 | 0 |
| FINAL | Slide & kỹ năng thuyết trình | 5 | 🔴 Nguy cơ < 70% | 0 | 0 | 1 | 0 |
| FINAL | Vấn đáp phản biện hội đồng | 6 | 👤 GV đánh giá | 0 | 0 | 0 | 1 |

## 2. 🚨 Vấn đề nghiêm trọng

Không phát hiện vấn đề nghiêm trọng (rò rỉ dữ liệu rõ ràng, dữ liệu định danh, sao chép cao).

## 3. Chi tiết theo rubric

### Hồ sơ nộp bài (điều kiện cần, không tính điểm)

#### 🟡 Cấu trúc & thông tin bài nộp

- ⚠️ **submission.json khớp tên thư mục và ngân hàng đề tài** `S.MANIFEST` — `topic_slug` = `te_nga_ddi_ai` không có trong ngân hàng đề tài (rubric/topics/) — nếu là đề tài tự đề xuất cần giảng viên duyệt; công cụ dùng yêu cầu chung theo nhóm đề tài
  - 💡 Đồng bộ tên thư mục và các trường trong `submission.json`.
- ✅ **README.md tóm tắt bài làm đã điền (không còn nội dung mẫu)** `S.README`
- ⚠️ **Thành viên ghi bằng MSSV (không dùng họ tên thật)** `S.MEMBERS` — 1/1 giá trị không giống MSSV (6–10 chữ số): `202414856, 202414831`
  - 💡 Kiểm tra lại `members` trong `submission.json`.
- ✅ **Có báo cáo đọc được (report/: .md/.tex/.docx/.pdf)** `S.REPORT_PRESENT` — 2 tài liệu báo cáo (md): `report/bai_kiem_tra/kiem_tra_lan_2.md`, `report/bai_kiem_tra/kiem_tra_lan_3.md`
- ➖ **Sản phẩm bàn giao theo hướng dẫn của đề tài** `S.TOPIC_FILES` — Đề tài không quy định tên file bàn giao cụ thể.

### Milestone 1 (Tuần 3) — Đề cương lâm sàng & thẩm định dữ liệu EDA — 15%

#### 🟢 Tính cấp thiết & phát biểu bài toán (4 đ)
> Mức Xuất sắc: Xác định rõ bài toán y tế, đối tượng bệnh nhân, Input (X) và Output (Y); phân tích chi phí sai lầm bất đối xứng (FP vs FN).

- ✅ **Phát biểu bài toán: Input/Output, bối cảnh lâm sàng, chi phí FP vs FN** `M1.PROBLEM` — Đủ 3 thành phần.
  - `report/bai_kiem_tra/kiem_tra_lan_2.md:119` — `| Tool | Used for which part | How the team verified the output |`
  - `report/bai_kiem_tra/kiem_tra_lan_3.md:269` — `|Đánh giá rủi ro liên quan đến thuốc còn chưa đầy đủ.|Các phương pháp hiện tại thường đánh giá riêng biệt tìn…`
  - `report/bai_kiem_tra/kiem_tra_lan_3.md:13` — `| Metric chính + lý do FP/FN | KT1 Phần I | |Đã hoàn thành. Metric chính ROC-AUC = 0,7460 (sd 0,0030). Phụ: P…`

#### 🟢 Khảo sát y văn (Related Works) (4 đ)
> Mức Xuất sắc: Bảng ma trận so sánh ≥ 10 bài báo Q1/Q2 (3–5 năm gần nhất): Dataset, Kiến trúc, F1/AUC, XAI và nhược điểm cụ thể.

- ✅ **Khảo sát y văn đủ số lượng bài báo** `M1.LIT_COUNT` — Ước lượng 12 tài liệu (bib: 0, DOI: 12, citekey: 0, mục tham khảo: 0); yêu cầu ≥ 10.
- ✅ **Bảng ma trận so sánh y văn (Dataset, phương pháp, kết quả, hạn chế)** `M1.LIT_MATRIX`
  - `report/bai_kiem_tra/kiem_tra_lan_2.md:19` — `| # | Paper (authors, year) | DOI / link | Dataset (n, source) | Method | Main result (metric, value) | Exter…`

#### 🔴 Thẩm định & khám phá dữ liệu (EDA) (5 đ)
> Mức Xuất sắc: Notebook EDA hoàn chỉnh: phân bố nhãn (imbalance), tuổi/giới, ma trận tương quan, trực quan mẫu ảnh/tín hiệu.

- ❌ **EDA: phân bố nhãn, dữ liệu khuyết, tương quan, trực quan hóa đặc thù y sinh** `M1.EDA` — Dấu hiệu EDA: Dữ liệu khuyết. Còn thiếu: Phân bố nhãn / mất cân bằng, Tương quan, Trực quan hóa, Nhân khẩu học (tuổi/giới).
  - 💡 Notebook EDA nên có: phân bố nhãn (mức mất cân bằng), ma trận/biểu đồ dữ liệu khuyết, phân bố tuổi/giới, ma trận tương quan và trực quan mẫu ảnh/tín hiệu.

#### 👤 Kỷ luật Git & báo cáo tuần (2 đ)
> Mức Xuất sắc: Nhánh gd1, gd2 chuẩn mực; Issue báo cáo tuần đúng hạn; commit message đúng quy ước <type>(<scope>): <subject>.

- 👤 **Kỷ luật Git: nhánh gd1–gd7, commit chuẩn, Issue báo cáo tuần** `M1.GIT` — 7 commit chạm thư mục, 0/7 đúng chuẩn `<type>(<scope>): <subject>`; chưa khai báo `repo_link_optional`
  - 💡 Khai báo repo nhóm trong `submission.json` (`repo_link_optional`) để GV kiểm tra nhánh gd1–gd7, Issue báo cáo tuần và PR nghiệm thu từng mốc.

### Milestone 2 (Tuần 6) — Tiền xử lý Zero-Leakage & mô hình Baseline — 20%

#### 🔴 Quy tắc thép chống rò rỉ (Zero-Leakage) (8 đ)
> Mức Xuất sắc: Có assert chứng minh Train và Test độc lập 100% về patient_id; Scaler chỉ fit trên Train; xử lý dữ liệu khuyết không nhìn trước Test.

- ❌ **Chia tập ở mức bệnh nhân (patient-level split)** `M2.SPLIT_PATIENT` — Chưa có mã nguồn.
- ⚠️ **Có assert tự động chứng minh Train ∩ Test = ∅ (theo patient_id)** `M2.SPLIT_ASSERT` — Chưa thấy assertion kiểm tra độc lập bệnh nhân.
  - 💡 Thêm: `assert set(train.patient_id).isdisjoint(set(test.patient_id))` ngay sau bước chia — đây là yêu cầu mức Xuất sắc của tiêu chí Zero-Leakage (8 đ).
- ➖ **Scaler/Imputer/Feature selection chỉ fit trên Train** `M2.LEAK_FIT` — Không dùng scaler/imputer/feature selection.
- ➖ **SMOTE/oversampling chỉ áp dụng trên Train** `M2.LEAK_RESAMPLE` — Không dùng SMOTE/oversampling.
- ➖ **Không cross-validate trên dữ liệu đã SMOTE (lạc quan giả tạo)** `M2.LEAK_CV_RESAMPLED`
- ✅ **Điền khuyết bằng thống kê toàn bộ dữ liệu trước khi chia** `M2.LEAK_FILLNA`

#### 🔴 Kỹ thuật tiền xử lý đặc thù y sinh (5 đ)
> Mức Xuất sắc: Lọc nhiễu dải thông/Wavelet (tín hiệu), Windowing/chuẩn hóa HU (ảnh DICOM), hoặc mã hóa/điền khuyết lâm sàng (EHR) — có giải thích lý do y sinh.

- ❌ **Tiền xử lý đặc thù y sinh theo loại dữ liệu** `M2.PREPROCESS` — Ít dấu hiệu tiền xử lý đặc thù (tabular): không có
  - 💡 Bổ sung tiền xử lý đặc thù: điền khuyết (fit trên Train), mã hóa biến phân loại, xử lý ngoại lai — và giải thích lý do y sinh.

#### 🔴 Mô hình Baseline đối chứng (5 đ)
> Mức Xuất sắc: ≥ 2 mô hình Baseline (Scikit-Learn cổ điển hoặc CNN/MLP chuẩn); bảng độ đo cơ sở làm mốc tham chiếu.

- ❌ **Có ≥ 2 mô hình Baseline đối chứng** `M2.BASELINE` — Mô hình phát hiện: không có.
  - 💡 Xây ≥ 2 baseline (vd Logistic Regression + Random Forest, hoặc CNN chuẩn) và ghi bảng độ đo cơ sở làm mốc tham chiếu trước khi làm mô hình đề xuất.

#### 👤 Quy trình Pull Request & Review (2 đ)
> Mức Xuất sắc: PR nghiệm thu đúng mẫu, đính kèm Biomedical Reproducibility Checklist và bằng chứng kỹ thuật rõ ràng.

- 👤 **PR nghiệm thu đúng mẫu, có Biomedical Reproducibility Checklist** `M2.PR` — Kiểm tra mô tả PR (mẫu `.github/PULL_REQUEST_TEMPLATE.md`).

### Milestone 3 (Tuần 10) — Mô hình đề xuất & Ablation Study — 25%

#### 👤 Tính sáng tạo & hợp lý của mô hình (10 đ)
> Mức Xuất sắc: Kiến trúc đề xuất rõ ràng, có căn cứ khoa học vững chắc (kết hợp trích xuất cục bộ + ngữ cảnh dài; hàm loss chống mất cân bằng).

- 👤 **Mô hình đề xuất có căn cứ (khác baseline)** `M3.PROPOSED` — 0 mô hình, 0 kiến trúc tự định nghĩa; tính sáng tạo/căn cứ khoa học do GV đánh giá (10 đ).
  - `report/bai_kiem_tra/kiem_tra_lan_2.md:68` — `| Complete proposed model and hyperparameter tuning | 202414856 / 202414831 | Week12 | Week12 | Not started |`

#### 🟡 Nghiên cứu loại bỏ (Ablation Study) (8 đ)
> Mức Xuất sắc: Định lượng đóng góp độc lập của từng thành phần (bỏ module A, đổi hàm loss B, bỏ augmentation C).

- ⚠️ **Ablation study định lượng đóng góp từng thành phần** `M3.ABLATION` — Có dấu hiệu ablation nhưng chưa đủ cả code và bảng/mục trong báo cáo.
  - `report/bai_kiem_tra/kiem_tra_lan_2.md:27` — `| 7 | Xue et al. (2021). Persistent polypharmacy and fall injury risk: the Health, Aging and Body Composition…`
  - 💡 Trình bày bảng ablation: mỗi dòng bỏ/đổi 1 thành phần (module, hàm loss, augmentation, SMOTE, nhóm đặc trưng) và Δ độ đo so với mô hình đầy đủ.

#### 🔴 Kỹ thuật huấn luyện & chống quá khớp (4 đ)
> Mức Xuất sắc: Regularization đúng (Dropout, Weight Decay, Early Stopping trên Val Loss); kiểm soát learning rate (Cosine Annealing/Warmup).

- ❌ **Kỹ thuật huấn luyện & kiểm soát quá khớp** `M3.REGULARIZATION` — Kỹ thuật: không có; đồ thị loss/learning curve: chưa thấy.
  - 💡 Dùng Early Stopping trên Val loss, Dropout/Weight decay (DL) hoặc CV + giới hạn độ sâu (ML cổ điển); vẽ đường cong Train/Val để chứng minh không quá khớp.

#### 🔴 Theo dõi huấn luyện (MLOps Tracking) (3 đ)
> Mức Xuất sắc: Weights & Biases hoặc TensorBoard; link dashboard công khai trực quan Loss/Metrics theo epoch.

- ❌ **Theo dõi huấn luyện (W&B / TensorBoard)** `M3.TRACKING` — Không lưu log huấn luyện.
  - 💡 Tích hợp W&B (`wandb.init`, `wandb.log`) hoặc TensorBoard `SummaryWriter`.

### Milestone 4 (Tuần 12) — Đánh giá đa độ đo & tích hợp XAI — 15%

#### 🟡 Hệ thống đa độ đo y tế & khoảng tin cậy (6 đ)
> Mức Xuất sắc: Sensitivity, Specificity, Macro F1, ROC-AUC, PR-AUC; 95% CI (Bootstrap); Calibration curve.

- ⚠️ **Hệ thống đa độ đo y tế phù hợp loại bài toán** `M4.METRICS` — Loại bài toán: binary. Độ đo có: Sensitivity/Recall, F1, ROC-AUC, PR-AUC, Precision. Thiếu: Specificity.
  - `report/bai_kiem_tra/kiem_tra_lan_2.md:21` — `| 1 | Ramos et al. (2023). Effect of polypharmacy and FRIDs on falls among Brazilian older adults: The SABE c…`
  - `report/bai_kiem_tra/kiem_tra_lan_3.md:85` — `|M4 — Báo cáo chỉ số|🟡|Có ROC-AUC, PR-AUC, Brier, Sens, Spec, PPV, NPV, ma trận nhầm lẫn, đường hiệu chuẩn. T…`
  - 💡 Bổ sung Specificity; ưu tiên Sensitivity khi FN nguy hiểm hơn FP.
- ✅ **Khoảng tin cậy 95% (Bootstrap)** `M4.CI`
  - `report/bai_kiem_tra/kiem_tra_lan_2.md:21` — `| 1 | Ramos et al. (2023). Effect of polypharmacy and FRIDs on falls among Brazilian older adults: The SABE c…`
- ⚠️ **Đường cong hiệu chuẩn (Calibration curve / Brier)** `M4.CALIBRATION` — Chỉ thấy nhắc trong báo cáo, chưa thấy code.
  - `report/bai_kiem_tra/kiem_tra_lan_2.md:70` — `| Final evaluation, calibration and report preparation | 202414856 / 202414831 | Final – Week 15 | To be conf…`
  - 💡 Vẽ `CalibrationDisplay` + Brier score: bác sĩ dùng XÁC SUẤT dự báo, không chỉ nhãn.

#### 🔴 Khả năng giải thích y khoa (XAI) (6 đ)
> Mức Xuất sắc: Grad-CAM (ảnh/tín hiệu) hoặc SHAP (bảng/EHR); ≥ 3 ca True Positive và ≥ 2 ca False Positive/Negative kèm đối chiếu giải phẫu học.

- ❌ **Kh�� năng giải thích (Grad-CAM / SHAP) phù hợp loại dữ liệu** `M4.XAI` — Không có module XAI (cần LIME hoặc SHAP).
  - `report/bai_kiem_tra/kiem_tra_lan_2.md:15` — `- Inclusion: Focusing on effects of polypharmacy on increasing fall-risk among the elderly. Bonus attention f…`
  - 💡 Tích hợp LIME hoặc SHAP; trực quan hóa ≥3 ca True Positive và ≥2 ca FP/FN, đối chiếu giải phẫu/sinh lý.
- 👤 **XAI theo ca: ≥3 TP + ≥2 FP/FN, đối chiếu giải phẫu/sinh lý** `M4.XAI_CASES` — GV kiểm tra số ca và mức khớp kiến thức lâm sàng. Có nhắc tới TP/FP/FN trong báo cáo.
  - `report/bai_kiem_tra/kiem_tra_lan_3.md:13` — `| Metric chính + lý do FP/FN | KT1 Phần I | |Đã hoàn thành. Metric chính ROC-AUC = 0,7460 (sd 0,0030). Phụ: P…`
  - `report/bai_kiem_tra/kiem_tra_lan_3.md:88` — `| Mã check | Mức (❌/⚠️) | file:dòng | Lỗi thật / dương tính giả | Hành động (SHA sửa / giải trình) | Người xử…`

#### 🟡 Phân tích lỗi sai (Error Analysis) (3 đ)
> Mức Xuất sắc: Phân tích confusion matrix, chỉ ra nguyên nhân y học của dự đoán sai (nhiễu, ca giáp ranh, nhãn hiếm).

- ⚠️ **Phân tích lỗi sai (confusion matrix + nguyên nhân y học)** `M4.ERROR_ANALYSIS` — Có confusion matrix hoặc nhắc lỗi, nhưng chưa phân tích nguyên nhân.
  - `report/bai_kiem_tra/kiem_tra_lan_3.md:13` — `| Metric chính + lý do FP/FN | KT1 Phần I | |Đã hoàn thành. Metric chính ROC-AUC = 0,7460 (sd 0,0030). Phụ: P…`
  - 💡 Phân tích từng nhóm lỗi: nhiễu tín hiệu/ảnh, ca giáp ranh, nhãn hiếm — kèm ví dụ cụ thể.

### Chung kết (Tuần 15) — Bài báo, mã nguồn & vấn đáp — 25%

#### 🔴 Chất lượng bài báo IEEE (8 đ)
> Mức Xuất sắc: Đúng chuẩn IEEE; logic IMRAD chặt chẽ; sơ đồ/bảng chuẩn xuất bản; trích dẫn BibTeX chuẩn xác; có mục AI Disclosure.

- ❌ **Cấu trúc báo cáo đủ các mục bắt buộc** `F.PAPER_STRUCTURE` — Có 2/8 mục; thiếu: Abstract / Tóm tắt, Introduction / Đặt vấn đề, Methods / Phương pháp, Discussion / Thảo luận, Conclusion / Kết luận, References / Tài liệu tham khảo.
  - `report/bai_kiem_tra/kiem_tra_lan_2.md:7` — `A. Literature review and research gaps`
  - `report/bai_kiem_tra/kiem_tra_lan_2.md:48` — `B. Results and timeline`
  - 💡 Bổ sung các mục còn thiếu theo cấu trúc IMRAD; mỗi mục có tiêu đề rõ ràng.
- ⚠️ **Định dạng bài báo chuẩn IEEE (Overleaf IEEEtran / Markdown đủ Abstract + Index Terms)** `F.IEEE_FORMAT` — Chưa thấy template IEEE hoặc Abstract + Index Terms.
  - 💡 Viết trên Overleaf template IEEEtran (conference) — bảng/hình theo chuẩn xuất bản.
- ✅ **Nêu trung thực hạn chế của nghiên cứu** `F.LIMITATIONS` — Nêu hạn chế trong phần Thảo luận.
  - `report/bai_kiem_tra/kiem_tra_lan_2.md:19` — `| # | Paper (authors, year) | DOI / link | Dataset (n, source) | Method | Main result (metric, value) | Exter…`
- ⚠️ **Tuyên bố sử dụng AI (mục Disclosure + docs/ai_disclosure_log.md)** `F.AI_DISCLOSURE` — Thiếu: file `docs/ai_disclosure_log.md` lưu prompt quan trọng.
  - `report/bai_kiem_tra/kiem_tra_lan_3.md:115` — `|AI Disclosure + docs/ai_disclosure_log.md|Đạt|Đã có khai báo phụ lục Group15_Appendix|---|`
  - 💡 Khai báo: tên công cụ AI, mục đích sử dụng cụ thể, và tuyên bố nhóm chịu trách nhiệm 100% nội dung (Phần VII của Khung quản lý).
- ✅ **Đóng góp tác giả theo CRediT** `F.CREDIT`
  - `report/bai_kiem_tra/kiem_tra_lan_3.md:151` — `| Vai trò CRediT | MSSV/alias | Sản phẩm chính | Bằng chứng | Khác KT1? |`

#### 🔴 Tính tái lập của mã nguồn (6 đ)
> Mức Xuất sắc: Repo sạch; requirements.txt cố định phiên bản; README 1 lệnh tái lập; cố định random seed; không file rác/data nặng.

- ❌ **requirements.txt / environment.yml cố định phiên bản** `F.REQUIREMENTS` — Không có file môi trường. README chỉ liệt kê `pip install` không cố định phiên bản.
  - `README.md:23` — `pip install -r requirements.txt`
  - 💡 Tạo `requirements.txt` bằng `pip freeze` (lọc gói cần thiết), dạng `scikit-learn==1.5.2`.
- ✅ **README hướng dẫn tái lập (lý tưởng: 1 lệnh)** `F.README_RUN` — Lệnh tái lập: `python -m venv`.
  - `README.md:45` — `3. Lệnh tái lập`
- ➖ **Cố định random seed** `F.SEED` — Không có mã nguồn.
- ✅ **Không hard-code đường dẫn tuyệt đối** `F.ABS_PATH`
- ➖ **Notebook đã chạy tuần tự từ đầu (Restart & Run All), không lỗi** `F.NOTEBOOK_EXEC` — Không có notebook.
- ✅ **Repo sạch: không file rác, trọng số/dữ liệu nặng** `F.JUNK`

#### 🔴 Slide & kỹ năng thuyết trình (5 đ)
> Mức Xuất sắc: Slide trực quan, tập trung bài toán lâm sàng, kiến trúc cốt lõi và bảng đối chứng; trình bày 10–12 phút.

- ❌ **Slide thuyết trình** `F.SLIDES` — Chưa có slide trong `slides/`.
  - 💡 Slide 10–12 phút: bài toán lâm sàng → kiến trúc → bảng đối chứng → XAI → hạn chế.

#### 👤 Vấn đáp phản biện hội đồng (6 đ)
> Mức Xuất sắc: Trả lời chính xác câu hỏi về giải thuật, y sinh và hạn chế; mọi thành viên đều tham gia trả lời.

- 👤 **Vấn đáp phản biện (mọi thành viên trả lời)** `F.QA` — Đánh giá tại buổi bảo vệ — xem câu hỏi gợi ý ở cuối báo cáo.

## 4. Liêm chính học thuật & dữ liệu (Phần IV)

- ✅ **Không có cột định danh bệnh nhân (PHI/PII) trong dữ liệu nộp** `I.PHI`
- ✅ **Dữ liệu commit đúng giấy phép (không phân phối lại dữ liệu cần credentialed access)** `I.DATA_LICENSE`
- ➖ **Trích dẫn truy vết được (citekey ∈ .bib, DOI có thật)** `I.CITATION_INTEGRITY` — Không có trích dẫn dạng citekey để đối chiếu.
- ⚠️ **Số liệu báo cáo truy vết được tới output thực của code** `I.RESULT_TRACE` — Báo cáo có 69 số liệu trong bảng nhưng bài nộp không có output để đối chiếu (notebook đã chạy, results.json/csv, log).
  - 💡 Commit notebook đã chạy (có output) hoặc file kết quả (`results.json`, `ablation_results.json`) do code sinh ra — mọi con số trong báo cáo phải truy vết được.
  - ⚖️ Nếu số liệu bịa đặt: Phần IV.5 — sao chép/bịa số liệu/trích dẫn ma: hủy kết quả dự án (0 điểm) và chuyển Hội đồng Kỷ luật.
- ✅ **Không sao chép bài nhóm khác / code minh họa công khai** `I.SIMILARITY` — So khớp với 1 nguồn; trùng cao nhất 0%.
- 👤 **Bằng chứng đóng góp của từng thành viên (Zero Freerider)** `I.CONTRIBUTION` — 7 commit, 1 tác giả commit / 1 thành viên.
- ➖ **Nộp đúng hạn** `I.DEADLINE` — Không cung cấp `--deadline`.

## 5. 💡 Phương án nâng cao chất lượng

### Tầng 1 — Sửa ngay (đang ở mức “Cần cải thiện” hoặc dính chính sách trừ điểm)

1. **EDA: phân bố nhãn, dữ liệu khuyết, tương quan, trực quan hóa đặc thù y sinh** (quan trọng) — Notebook EDA nên có: phân bố nhãn (mức mất cân bằng), ma trận/biểu đồ dữ liệu khuyết, phân bố tuổi/giới, ma trận tương quan và trực quan mẫu ảnh/tín hiệu.
2. **Tiền xử lý đặc thù y sinh theo loại dữ liệu** (quan trọng) — Bổ sung tiền xử lý đặc thù: điền khuyết (fit trên Train), mã hóa biến phân loại, xử lý ngoại lai — và giải thích lý do y sinh.
3. **Có ≥ 2 mô hình Baseline đối chứng** (quan trọng) — Xây ≥ 2 baseline (vd Logistic Regression + Random Forest, hoặc CNN chuẩn) và ghi bảng độ đo cơ sở làm mốc tham chiếu trước khi làm mô hình đề xuất.
4. **Kỹ thuật huấn luyện & kiểm soát quá khớp** (quan trọng) — Dùng Early Stopping trên Val loss, Dropout/Weight decay (DL) hoặc CV + giới hạn độ sâu (ML cổ điển); vẽ đường cong Train/Val để chứng minh không quá khớp.
5. **Khả năng giải thích (Grad-CAM / SHAP) phù hợp loại dữ liệu** (quan trọng) — Tích hợp LIME hoặc SHAP; trực quan hóa ≥3 ca True Positive và ≥2 ca FP/FN, đối chiếu giải phẫu/sinh lý.
6. **Cấu trúc báo cáo đủ các mục bắt buộc** (quan trọng) — Bổ sung các mục còn thiếu theo cấu trúc IMRAD; mỗi mục có tiêu đề rõ ràng.
7. **requirements.txt / environment.yml cố định phiên bản** (quan trọng) — Tạo `requirements.txt` bằng `pip freeze` (lọc gói cần thiết), dạng `scikit-learn==1.5.2`.
8. **Theo dõi huấn luyện (W&B / TensorBoard)** (nhỏ) — Tích hợp W&B (`wandb.init`, `wandb.log`) hoặc TensorBoard `SummaryWriter`.
9. **Slide thuyết trình** (nhỏ) — Slide 10–12 phút: bài toán lâm sàng → kiến trúc → bảng đối chứng → XAI → hạn chế.

### Tầng 2 — Nâng lên mức “Xuất sắc” của rubric

1. **Có assert tự động chứng minh Train ∩ Test = ∅ (theo patient_id)** — Thêm: `assert set(train.patient_id).isdisjoint(set(test.patient_id))` ngay sau bước chia — đây là yêu cầu mức Xuất sắc của tiêu chí Zero-Leakage (8 đ).
2. **Ablation study định lượng đóng góp từng thành phần** — Trình bày bảng ablation: mỗi dòng bỏ/đổi 1 thành phần (module, hàm loss, augmentation, SMOTE, nhóm đặc trưng) và Δ độ đo so với mô hình đầy đủ.
3. **Hệ thống đa độ đo y tế phù hợp loại bài toán** — Bổ sung Specificity; ưu tiên Sensitivity khi FN nguy hiểm hơn FP.
4. **Phân tích lỗi sai (confusion matrix + nguyên nhân y học)** — Phân tích từng nhóm lỗi: nhiễu tín hiệu/ảnh, ca giáp ranh, nhãn hiếm — kèm ví dụ cụ thể.
5. **Tuyên bố sử dụng AI (mục Disclosure + docs/ai_disclosure_log.md)** — Khai báo: tên công cụ AI, mục đích sử dụng cụ thể, và tuyên bố nhóm chịu trách nhiệm 100% nội dung (Phần VII của Khung quản lý).
6. **Số liệu báo cáo truy vết được tới output thực của code** — Commit notebook đã chạy (có output) hoặc file kết quả (`results.json`, `ablation_results.json`) do code sinh ra — mọi con số trong báo cáo phải truy vết được.
7. **submission.json khớp tên thư mục và ngân hàng đề tài** — Đồng bộ tên thư mục và các trường trong `submission.json`.
8. **Thành viên ghi bằng MSSV (không dùng họ tên thật)** — Kiểm tra lại `members` trong `submission.json`.
9. **Đường cong hiệu chuẩn (Calibration curve / Brier)** — Vẽ `CalibrationDisplay` + Brier score: bác sĩ dùng XÁC SUẤT dự báo, không chỉ nhãn.
10. **Định dạng bài báo chuẩn IEEE (Overleaf IEEEtran / Markdown đủ Abstract + Index Terms)** — Viết trên Overleaf template IEEEtran (conference) — bảng/hình theo chuẩn xuất bản.

### Tầng 3 — Vượt rubric, hướng tới bài báo khoa học (chọn 2–3 hướng phù hợp)

1. **Đánh giá lặp lại thay vì 1 lần chia tập** — Với cỡ mẫu nhỏ, 1 lần chia Train/Test dao động mạnh theo random_state. Dùng RepeatedStratifiedKFold (vd 5×10) hoặc nested CV (vòng trong chọn siêu tham số, vòng ngoài đánh giá), báo cáo mean ± SD kèm 95% CI. *(Tham khảo: Chương 4 — Stratified K-fold)*
2. **Kiểm định thống kê khi so sánh mô hình** — Đừng kết luận “vượt trội” chỉ từ chênh lệch vài điểm %: dùng DeLong test cho 2 ROC-AUC trên cùng tập Test, McNemar cho 2 bộ dự đoán, hoặc bootstrap hiệu số độ đo kèm 95% CI. *(Tham khảo: Chương 4 — Đánh giá mô hình)*
3. **Decision Curve Analysis (net benefit)** — Vẽ đường cong quyết định so sánh mô hình với chiến lược “can thiệp tất cả / không can thiệp ai” trên dải ngưỡng nguy cơ — chứng minh lợi ích lâm sàng, không chỉ độ chính xác thống kê.
4. **Phân tích hiệu năng theo nhóm con (fairness)** — Báo cáo độ đo riêng theo tuổi, giới, mức độ bệnh, thiết bị/cơ sở thu thập để phát hiện thiên vị thuật toán; nêu nhóm nào mô hình kém và giả thuyết nguyên nhân. *(Tham khảo: Chương 1 — Y đức AI, thiên vị thuật toán)*
5. **Định lượng bất định & cơ chế “từ chối dự đoán”** — MC Dropout, deep ensembles hoặc conformal prediction để mô hình biết khi nào không chắc chắn và chuyển ca cho bác sĩ — phù hợp triết lý hỗ trợ (không thay thế) quyết định lâm sàng.
6. **SHAP sâu hơn: dependence plot & độ ổn định** — Vẽ SHAP dependence plot cho 2–3 đặc trưng quan trọng nhất, đối chiếu ngưỡng sinh lý/lâm sàng; kiểm tra xếp hạng đặc trưng có ổn định qua các fold CV hay không.

## 6. Dành cho giảng viên/TA

**Cần đánh giá thủ công:**

- [ ] Kỷ luật Git: nhánh gd1–gd7, commit chuẩn, Issue báo cáo tuần — 7 commit chạm thư mục, 0/7 đúng chuẩn `<type>(<scope>): <subject>`; chưa khai báo `repo_link_optional`
- [ ] PR nghiệm thu đúng mẫu, có Biomedical Reproducibility Checklist — Kiểm tra mô tả PR (mẫu `.github/PULL_REQUEST_TEMPLATE.md`).
- [ ] Mô hình đề xuất có căn cứ (khác baseline) — 0 mô hình, 0 kiến trúc tự định nghĩa; tính sáng tạo/căn cứ khoa học do GV đánh giá (10 đ).
- [ ] XAI theo ca: ≥3 TP + ≥2 FP/FN, đối chiếu giải phẫu/sinh lý — GV kiểm tra số ca và mức khớp kiến thức lâm sàng. Có nhắc tới TP/FP/FN trong báo cáo.
- [ ] Vấn đáp phản biện (mọi thành viên trả lời) — Đánh giá tại buổi bảo vệ — xem câu hỏi gợi ý ở cuối báo cáo.
- [ ] Bằng chứng đóng góp của từng thành viên (Zero Freerider) — 7 commit, 1 tác giả commit / 1 thành viên.

**Ghi chú của công cụ:**

- Không đọc được nội dung PDF `kiem_tra_lan_1.pdf` (máy thiếu `pdftotext`/poppler-utils).
