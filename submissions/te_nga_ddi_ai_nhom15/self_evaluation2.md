| | |
|---|---|
| Đề tài | 3.3 (`te_nga_ddi_ai`) · dữ liệu: tabular · tiêu chuẩn 15 tuần |
| Nhóm | `nhom15` · 1 thành viên |
| Rubric | [Rubric 100 điểm — 4 Milestone + Chung kết (15 tuần)](https://fossbk-spec.github.io/hmyt-book/du_an_mon_hoc) · mốc đánh giá: **FINAL** (tích lũy từ M1) |
| Đã quét | 26 file: 10 .py, 0 notebook, 3 tài liệu báo cáo, 19 mục .bib |
| Công cụ | `review_project.py` v1.0.0 · 2026-12-28 · offline (thêm `--online` để xác minh DOI) |

## 1. Tóm tắt

✅ 23 đạt · ⚠️ 10 cần cải thiện · ❌ 5 chưa đạt · 👤 6 cần GV đánh giá · ➖ 5 không áp dụng

| Mốc | Tiêu chí rubric | Điểm | Dự báo (tự động) | ✅ | ⚠️ | ❌ | 👤 |
|---|---|:---:|---|:---:|:---:|:---:|:---:|
| M0 | Cấu trúc & thông tin bài nộp | — | 🔴 Nguy cơ < 70% | 1 | 2 | 1 | 0 |
| M1 | Tính cấp thiết & phát biểu bài toán | 4 | 🟢 Dấu hiệu mức Xuất sắc (≥ 90%) | 1 | 0 | 0 | 0 |
| M1 | Khảo sát y văn (Related Works) | 4 | 🟢 Dấu hiệu mức Xuất sắc (≥ 90%) | 2 | 0 | 0 | 0 |
| M1 | Thẩm định & khám phá dữ liệu (EDA) | 5 | 🟢 Dấu hiệu mức Xuất sắc (≥ 90%) | 1 | 0 | 0 | 0 |
| M1 | Kỷ luật Git & báo cáo tuần | 2 | 👤 GV đánh giá | 0 | 0 | 0 | 1 |
| M2 | Quy tắc thép chống rò rỉ (Zero-Leakage) | 8 | 🔴 Nguy cơ < 70% | 1 | 2 | 1 | 0 |
| M2 | Kỹ thuật tiền xử lý đặc thù y sinh | 5 | 🟢 Dấu hiệu mức Xuất sắc (≥ 90%) | 1 | 0 | 0 | 0 |
| M2 | Mô hình Baseline đối chứng | 5 | 🟢 Dấu hiệu mức Xuất sắc (≥ 90%) | 1 | 0 | 0 | 0 |
| M2 | Quy trình Pull Request & Review | 2 | 👤 GV đánh giá | 0 | 0 | 0 | 1 |
| M3 | Tính sáng tạo & hợp lý của mô hình | 10 | 👤 GV đánh giá | 0 | 0 | 0 | 1 |
| M3 | Nghiên cứu loại bỏ (Ablation Study) | 8 | 🟢 Dấu hiệu mức Xuất sắc (≥ 90%) | 1 | 0 | 0 | 0 |
| M3 | Kỹ thuật huấn luyện & chống quá khớp | 4 | 🟡 Dấu hiệu mức Đạt (70–89%) | 0 | 1 | 0 | 0 |
| M3 | Theo dõi huấn luyện (MLOps Tracking) | 3 | 🟡 Dấu hiệu mức Đạt (70–89%) | 0 | 1 | 0 | 0 |
| M4 | Hệ thống đa độ đo y tế & khoảng tin cậy | 6 | 🟢 Dấu hiệu mức Xuất sắc (≥ 90%) | 3 | 0 | 0 | 0 |
| M4 | Khả năng giải thích y khoa (XAI) | 6 | 🔴 Nguy cơ < 70% | 0 | 0 | 1 | 1 |
| M4 | Phân tích lỗi sai (Error Analysis) | 3 | 🟢 Dấu hiệu mức Xuất sắc (≥ 90%) | 1 | 0 | 0 | 0 |
| FINAL | Chất lượng bài báo IEEE | 8 | 🔴 Nguy cơ < 70% | 2 | 2 | 1 | 0 |
| FINAL | Tính tái lập của mã nguồn | 6 | 🔴 Nguy cơ < 70% | 4 | 0 | 1 | 0 |
| FINAL | Slide & kỹ năng thuyết trình | 5 | 🟢 Dấu hiệu mức Xuất sắc (≥ 90%) | 1 | 0 | 0 | 0 |
| FINAL | Vấn đáp phản biện hội đồng | 6 | 👤 GV đánh giá | 0 | 0 | 0 | 1 |

## 2. 🚨 Vấn đề nghiêm trọng

Không phát hiện vấn đề nghiêm trọng (rò rỉ dữ liệu rõ ràng, dữ liệu định danh, sao chép cao).

## 3. Chi tiết theo rubric

### Hồ sơ nộp bài (điều kiện cần, không tính điểm)

#### 🔴 Cấu trúc & thông tin bài nộp

- ⚠️ **submission.json khớp tên thư mục và ngân hàng đề tài** `S.MANIFEST` — `topic_slug` = `te_nga_ddi_ai` không có trong ngân hàng đề tài (rubric/topics/) — nếu là đề tài tự đề xuất cần giảng viên duyệt; công cụ dùng yêu cầu chung theo nhóm đề tài
  - 💡 Đồng bộ tên thư mục và các trường trong `submission.json`.
- ❌ **README.md tóm tắt bài làm đã điền (không còn nội dung mẫu)** `S.README` — README còn nội dung mẫu: “(Điền các bước”
  - 💡 Thay toàn bộ phần trong ngoặc bằng thông tin thật của nhóm.
- ⚠️ **Thành viên ghi bằng MSSV (không dùng họ tên thật)** `S.MEMBERS` — 1/1 giá trị không giống MSSV (6–10 chữ số): `202414856, 202414831`
  - 💡 Kiểm tra lại `members` trong `submission.json`.
- ✅ **Có báo cáo đọc được (report/: .md/.tex/.docx/.pdf)** `S.REPORT_PRESENT` — 3 tài liệu báo cáo (docx, md): `report/Group15_Appendix.docx`, `report/bai_kiem_tra/kiem_tra_lan_2.md`, `report/bai_kiem_tra/kiem_tra_lan_3.md`
- ➖ **Sản phẩm bàn giao theo hướng dẫn của đề tài** `S.TOPIC_FILES` — Đề tài không quy định tên file bàn giao cụ thể.

### Milestone 1 (Tuần 3) — Đề cương lâm sàng & thẩm định dữ liệu EDA — 15%

#### 🟢 Tính cấp thiết & phát biểu bài toán (4 đ)
> Mức Xuất sắc: Xác định rõ bài toán y tế, đối tượng bệnh nhân, Input (X) và Output (Y); phân tích chi phí sai lầm bất đối xứng (FP vs FN).

- ✅ **Phát biểu bài toán: Input/Output, bối cảnh lâm sàng, chi phí FP vs FN** `M1.PROBLEM` — Đủ 3 thành phần.
  - `report/Group15_Appendix.docx:171` — `Model output & presentation`
  - `report/bai_kiem_tra/kiem_tra_lan_3.md:269` — `|Đánh giá rủi ro liên quan đến thuốc còn chưa đầy đủ.|Các phương pháp hiện tại thường đánh giá riêng biệt tìn…`
  - `report/bai_kiem_tra/kiem_tra_lan_3.md:13` — `| Metric chính + lý do FP/FN | KT1 Phần I | |Đã hoàn thành. Metric chính ROC-AUC = 0,7460 (sd 0,0030). Phụ: P…`

#### 🟢 Khảo sát y văn (Related Works) (4 đ)
> Mức Xuất sắc: Bảng ma trận so sánh ≥ 10 bài báo Q1/Q2 (3–5 năm gần nhất): Dataset, Kiến trúc, F1/AUC, XAI và nhược điểm cụ thể.

- ✅ **Khảo sát y văn đủ số lượng bài báo** `M1.LIT_COUNT` — Ước lượng 19 tài liệu (bib: 19, DOI: 12, citekey: 0, mục tham khảo: 0); yêu cầu ≥ 10.
- ✅ **Bảng ma trận so sánh y văn (Dataset, phương pháp, kết quả, hạn chế)** `M1.LIT_MATRIX`
  - `report/bai_kiem_tra/kiem_tra_lan_2.md:19` — `| # | Paper (authors, year) | DOI / link | Dataset (n, source) | Method | Main result (metric, value) | Exter…`

#### 🟢 Thẩm định & khám phá dữ liệu (EDA) (5 đ)
> Mức Xuất sắc: Notebook EDA hoàn chỉnh: phân bố nhãn (imbalance), tuổi/giới, ma trận tương quan, trực quan mẫu ảnh/tín hiệu.

- ✅ **EDA: phân bố nhãn, dữ liệu khuyết, tương quan, trực quan hóa đặc thù y sinh** `M1.EDA` — Dấu hiệu EDA: Phân bố nhãn / mất cân bằng, Dữ liệu khuyết, Tương quan, Trực quan hóa, Nhân khẩu học (tuổi/giới), Mẫu tín hiệu/ảnh. File EDA: `src/nhanes_eda.py`.
  - `src/nhanes_eda.py:174` — `ax.hist(df.loc[df.fall == 0, "age"], bins, density=True, color=NOFALL, alpha=.55, label="No fall",`
  - `src/nhanes_eda.py:9` — `tables : 01_cohort_flow.csv, 02_missingness.csv, 03_table1_fallers_vs_not.csv,`
  - `src/nhanes_eda.py:12` — `fig4_fall_rate_by_class.png, fig5_pair_counts_heatmap.png, fig6_drugs_by_age.png`

#### 👤 Kỷ luật Git & báo cáo tuần (2 đ)
> Mức Xuất sắc: Nhánh gd1, gd2 chuẩn mực; Issue báo cáo tuần đúng hạn; commit message đúng quy ước <type>(<scope>): <subject>.

- 👤 **Kỷ luật Git: nhánh gd1–gd7, commit chuẩn, Issue báo cáo tuần** `M1.GIT` — 56 commit chạm thư mục, 0/56 đúng chuẩn `<type>(<scope>): <subject>`; chưa khai báo `repo_link_optional`
  - 💡 Khai báo repo nhóm trong `submission.json` (`repo_link_optional`) để GV kiểm tra nhánh gd1–gd7, Issue báo cáo tuần và PR nghiệm thu từng mốc.

### Milestone 2 (Tuần 6) — Tiền xử lý Zero-Leakage & mô hình Baseline — 20%

#### 🔴 Quy tắc thép chống rò rỉ (Zero-Leakage) (8 đ)
> Mức Xuất sắc: Có assert chứng minh Train và Test độc lập 100% về patient_id; Scaler chỉ fit trên Train; xử lý dữ liệu khuyết không nhìn trước Test.

- ❌ **Chia tập ở mức bệnh nhân (patient-level split)** `M2.SPLIT_PATIENT` — Có chia tập nhưng không thấy dấu hiệu chia theo bệnh nhân (GroupKFold / groups= / patient_id).
  - `src/ablation_study.py:50` — `per_repeat.append(cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1])`
  - `src/acb_score.py:132` — `return np.mean([roc_auc_score(y, cross_val_predict(m, df[cols].to_numpy(float), y, method="predict_proba",`
  - 💡 Dùng `GroupKFold`/`GroupShuffleSplit(groups=patient_id)` hoặc chia trên danh sách ID bệnh nhân duy nhất; nếu dữ liệu thật sự 1 bản ghi = 1 bệnh nhân, chứng minh bằng assert + nêu trong báo cáo.
  - ⚖️ Nếu cùng 1 bệnh nhân nằm ở cả Train và Test: Phần IV.1 — rò rỉ dữ liệu: trừ 50% điểm cột mốc phát hiện lỗi, sửa và nộp lại PR trong 03 ngày.
- ⚠️ **Có assert tự động chứng minh Train ∩ Test = ∅ (theo patient_id)** `M2.SPLIT_ASSERT` — Chưa thấy assertion kiểm tra độc lập bệnh nhân.
  - 💡 Thêm: `assert set(train.patient_id).isdisjoint(set(test.patient_id))` ngay sau bước chia — đây là yêu cầu mức Xuất sắc của tiêu chí Zero-Leakage (8 đ).
- ⚠️ **Scaler/Imputer/Feature selection chỉ fit trên Train** `M2.LEAK_FIT` — Nghi vấn: Pipeline fit trên `X` (có vẻ là toàn bộ dữ liệu)
  - `src/train_fall_model.py:79` — `model.fit(X, y)`
  - 💡 Chia tập TRƯỚC, rồi `fit`/`fit_transform` chỉ trên Train và `transform` cho Val/Test; tốt nhất gói vào `sklearn.pipeline.Pipeline` để CV tự cô lập. Nếu bước fit chỉ phục vụ trực quan hóa EDA (vd PCA), tách hẳn khỏi pipeline mô hình và ghi chú rõ.
- ➖ **SMOTE/oversampling chỉ áp dụng trên Train** `M2.LEAK_RESAMPLE` — Không dùng SMOTE/oversampling.
- ➖ **Không cross-validate trên dữ liệu đã SMOTE (lạc quan giả tạo)** `M2.LEAK_CV_RESAMPLED`
- ✅ **Điền khuyết bằng thống kê toàn bộ dữ liệu trước khi chia** `M2.LEAK_FILLNA`

#### 🟢 Kỹ thuật tiền xử lý đặc thù y sinh (5 đ)
> Mức Xuất sắc: Lọc nhiễu dải thông/Wavelet (tín hiệu), Windowing/chuẩn hóa HU (ảnh DICOM), hoặc mã hóa/điền khuyết lâm sàng (EHR) — có giải thích lý do y sinh.

- ✅ **Tiền xử lý đặc thù y sinh theo loại dữ liệu** `M2.PREPROCESS` — Kỹ thuật (tabular): standardscaler, fillna, .clip(
  - `src/ablation_study.py:35` — `from sklearn.preprocessing import StandardScaler`
  - `src/ablation_study.py:91` — `df["acb_total"] = df.acb_total.fillna(0)`
  - `src/calibration_check.py:60` — `lp = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))`

#### 🟢 Mô hình Baseline đối chứng (5 đ)
> Mức Xuất sắc: ≥ 2 mô hình Baseline (Scikit-Learn cổ điển hoặc CNN/MLP chuẩn); bảng độ đo cơ sở làm mốc tham chiếu.

- ✅ **Có ≥ 2 mô hình Baseline đối chứng** `M2.BASELINE` — Mô hình phát hiện: LogisticRegression, RandomForestClassifier, HistGradientBoostingClassifier, XGBClassifier.
  - `src/ablation_study.py:46` — `model = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000))`
  - `src/model_benchmark.py:50` — `"Random forest": lambda: RandomForestClassifier(`
  - `src/model_benchmark.py:52` — `"Gradient boosting (sklearn HGB)": lambda: HistGradientBoostingClassifier(`

#### 👤 Quy trình Pull Request & Review (2 đ)
> Mức Xuất sắc: PR nghiệm thu đúng mẫu, đính kèm Biomedical Reproducibility Checklist và bằng chứng kỹ thuật rõ ràng.

- 👤 **PR nghiệm thu đúng mẫu, có Biomedical Reproducibility Checklist** `M2.PR` — Kiểm tra mô tả PR (mẫu `.github/PULL_REQUEST_TEMPLATE.md`).

### Milestone 3 (Tuần 10) — Mô hình đề xuất & Ablation Study — 25%

#### 👤 Tính sáng tạo & hợp lý của mô hình (10 đ)
> Mức Xuất sắc: Kiến trúc đề xuất rõ ràng, có căn cứ khoa học vững chắc (kết hợp trích xuất cục bộ + ngữ cảnh dài; hàm loss chống mất cân bằng).

- 👤 **Mô hình đề xuất có căn cứ (khác baseline)** `M3.PROPOSED` — 4 mô hình, 0 kiến trúc tự định nghĩa; tính sáng tạo/căn cứ khoa học do GV đánh giá (10 đ).
  - `report/bai_kiem_tra/kiem_tra_lan_2.md:68` — `| Complete proposed model and hyperparameter tuning | 202414856 / 202414831 | Week12 | Week12 | Not started |`

#### 🟢 Nghiên cứu loại bỏ (Ablation Study) (8 đ)
> Mức Xuất sắc: Định lượng đóng góp độc lập của từng thành phần (bỏ module A, đổi hàm loss B, bỏ augmentation C).

- ✅ **Ablation study định lượng đóng góp từng thành phần** `M3.ABLATION`
  - `src/ablation_study.py`
  - `report/Group15_Appendix.docx:211` — `L2-penalised logistic regression without class weights; 18 predictors; intercept and weight-learning procedur…`

#### 🟡 Kỹ thuật huấn luyện & chống quá khớp (4 đ)
> Mức Xuất sắc: Regularization đúng (Dropout, Weight Decay, Early Stopping trên Val Loss); kiểm soát learning rate (Cosine Annealing/Warmup).

- ⚠️ **Kỹ thuật huấn luyện & kiểm soát quá khớp** `M3.REGULARIZATION` — Kỹ thuật: C=, StratifiedKFold, class_weight, penalty=, min_samples_leaf, max_depth, reg_lambda; đồ thị loss/learning curve: chưa thấy.
  - `src/ablation_study.py:46` — `model = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000))`
  - `src/ablation_study.py:49` — `cv = StratifiedKFold(5, shuffle=True, random_state=s)`
  - 💡 Dùng Early Stopping trên Val loss, Dropout/Weight decay (DL) hoặc CV + giới hạn độ sâu (ML cổ điển); vẽ đường cong Train/Val để chứng minh không quá khớp.

#### 🟡 Theo dõi huấn luyện (MLOps Tracking) (3 đ)
> Mức Xuất sắc: Weights & Biases hoặc TensorBoard; link dashboard công khai trực quan Loss/Metrics theo epoch.

- ⚠️ **Theo dõi huấn luyện (W&B / TensorBoard)** `M3.TRACKING` — Có log ra file nhưng chưa có dashboard.
  - `src/calibration_check.py:94` — `res.to_csv(out / "calibration_metrics.csv")`
  - 💡 Tích hợp Weights & Biases/TensorBoard và dán link dashboard công khai vào README.

### Milestone 4 (Tuần 12) — Đánh giá đa độ đo & tích hợp XAI — 15%

#### 🟢 Hệ thống đa độ đo y tế & khoảng tin cậy (6 đ)
> Mức Xuất sắc: Sensitivity, Specificity, Macro F1, ROC-AUC, PR-AUC; 95% CI (Bootstrap); Calibration curve.

- ✅ **Hệ thống đa độ đo y tế phù hợp loại bài toán** `M4.METRICS` — Loại bài toán: binary. Độ đo có: Accuracy, Sensitivity/Recall, Specificity, F1, ROC-AUC, PR-AUC, Precision.
  - `report/Group15_Appendix.docx:340` — `Confusion matrix and sensitivity, specificity, PPV, NPV and accuracy are reported at the 80%-sensitivity thre…`
  - `src/hard_stops.py:15` — `model's sensitivity/specificity: python hard_stops.py`
- ✅ **Khoảng tin cậy 95% (Bootstrap)** `M4.CI`
  - `src/ablation_study.py:12` — `* a 95% CI comes from bootstrapping PATIENTS (1,000 resamples) on the paired out-of-fold`
  - `src/ablation_study.py:14` — `* the paired bootstrap compares two highly correlated sets of predictions, so its CI can`
- ✅ **Đường cong hiệu chuẩn (Calibration curve / Brier)** `M4.CALIBRATION`
  - `src/ablation_study.py:150` — `"PR_AUC": average_precision_score(y, p), "Brier": brier_score_loss(y, p),`

#### 🔴 Khả năng giải thích y khoa (XAI) (6 đ)
> Mức Xuất sắc: Grad-CAM (ảnh/tín hiệu) hoặc SHAP (bảng/EHR); ≥ 3 ca True Positive và ≥ 2 ca False Positive/Negative kèm đối chiếu giải phẫu học.

- ❌ **Khả năng giải thích (Grad-CAM / SHAP) phù hợp loại dữ liệu** `M4.XAI` — Không có module XAI (cần LIME hoặc SHAP).
  - `report/bai_kiem_tra/kiem_tra_lan_2.md:15` — `- Inclusion: Focusing on effects of polypharmacy on increasing fall-risk among the elderly. Bonus attention f…`
  - 💡 Tích hợp LIME hoặc SHAP; trực quan hóa ≥3 ca True Positive và ≥2 ca FP/FN, đối chiếu giải phẫu/sinh lý.
- 👤 **XAI theo ca: ≥3 TP + ≥2 FP/FN, đối chiếu giải phẫu/sinh lý** `M4.XAI_CASES` — GV kiểm tra số ca và mức khớp kiến thức lâm sàng. Có nhắc tới TP/FP/FN trong báo cáo.
  - `report/bai_kiem_tra/kiem_tra_lan_3.md:13` — `| Metric chính + lý do FP/FN | KT1 Phần I | |Đã hoàn thành. Metric chính ROC-AUC = 0,7460 (sd 0,0030). Phụ: P…`
  - `report/bai_kiem_tra/kiem_tra_lan_3.md:88` — `| Mã check | Mức (❌/⚠️) | file:dòng | Lỗi thật / dương tính giả | Hành động (SHA sửa / giải trình) | Người xử…`

#### 🟢 Phân tích lỗi sai (Error Analysis) (3 đ)
> Mức Xuất sắc: Phân tích confusion matrix, chỉ ra nguyên nhân y học của dự đoán sai (nhiễu, ca giáp ranh, nhãn hiếm).

- ✅ **Phân tích lỗi sai (confusion matrix + nguyên nhân y học)** `M4.ERROR_ANALYSIS`
  - `src/threshold_tuning.py:62` — `tn, fp, fn, tp = confusion_matrix(y, (p >= t).astype(int), labels=[0, 1]).ravel()`
  - `report/Group15_Appendix.docx:217` — `ROC-AUC 0.744, Brier 0.0667 (reference 0.0703), Brier skill score +0.052, calibration slope 0.90, CITL −0.00,…`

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
  - `report/Group15_Appendix.docx:225` — `Limitations`
- ⚠️ **Tuyên bố sử dụng AI (mục Disclosure + docs/ai_disclosure_log.md)** `F.AI_DISCLOSURE` — Thiếu: file `docs/ai_disclosure_log.md` lưu prompt quan trọng.
  - `report/bai_kiem_tra/kiem_tra_lan_3.md:115` — `|AI Disclosure + docs/ai_disclosure_log.md|Đạt|Đã có khai báo phụ lục Group15_Appendix|---|`
  - 💡 Khai báo: tên công cụ AI, mục đích sử dụng cụ thể, và tuyên bố nhóm chịu trách nhiệm 100% nội dung (Phần VII của Khung quản lý).
- ✅ **Đóng góp tác giả theo CRediT** `F.CREDIT`
  - `self_evaluation.md:188` — `- ✅ **Đóng góp tác giả theo CRediT** 'F.CREDIT'`

#### 🔴 Tính tái lập của mã nguồn (6 đ)
> Mức Xuất sắc: Repo sạch; requirements.txt cố định phiên bản; README 1 lệnh tái lập; cố định random seed; không file rác/data nặng.

- ✅ **requirements.txt / environment.yml cố định phiên bản** `F.REQUIREMENTS` — `requirements.txt` — 9/9 gói cố định phiên bản.
- ❌ **README hướng dẫn tái lập (lý tưởng: 1 lệnh)** `F.README_RUN` — Mục cách chạy lại còn để nội dung mẫu.
- ✅ **Cố định random seed** `F.SEED`
  - `src/model_benchmark.py:51` — `500, min_samples_leaf=20, max_features="sqrt", random_state=0, n_jobs=-1),`
- ✅ **Không hard-code đường dẫn tuyệt đối** `F.ABS_PATH`
- ➖ **Notebook đã chạy tuần tự từ đầu (Restart & Run All), không lỗi** `F.NOTEBOOK_EXEC` — Không có notebook.
- ✅ **Repo sạch: không file rác, trọng số/dữ liệu nặng** `F.JUNK`

#### 🟢 Slide & kỹ năng thuyết trình (5 đ)
> Mức Xuất sắc: Slide trực quan, tập trung bài toán lâm sàng, kiến trúc cốt lõi và bảng đối chứng; trình bày 10–12 phút.

- ✅ **Slide thuyết trình** `F.SLIDES`
  - `slides/176060_N15_MACHINE LEARNING PREDICTION OF FALL RISK THROUGH POLYPHARMACY AND DRUG-DRUG INTERACTIONS.pdf`

#### 👤 Vấn đáp phản biện hội đồng (6 đ)
> Mức Xuất sắc: Trả lời chính xác câu hỏi về giải thuật, y sinh và hạn chế; mọi thành viên đều tham gia trả lời.

- 👤 **Vấn đáp phản biện (mọi thành viên trả lời)** `F.QA` — Đánh giá tại buổi bảo vệ — xem câu hỏi gợi ý ở cuối báo cáo.

## 4. Liêm chính học thuật & dữ liệu (Phần IV)

- ✅ **Không có cột định danh bệnh nhân (PHI/PII) trong dữ liệu nộp** `I.PHI`
- ✅ **Dữ liệu commit đúng giấy phép (không phân phối lại dữ liệu cần credentialed access)** `I.DATA_LICENSE`
- ⚠️ **Trích dẫn truy vết được (citekey ∈ .bib, DOI có thật)** `I.CITATION_INTEGRITY` — 4/19 mục .bib thiếu DOI
  - 💡 Nộp `references.bib` có trường `doi` cho mọi mục; kiểm tra bằng `--online` (Crossref).
- ⚠️ **Số liệu báo cáo truy vết được tới output thực của code** `I.RESULT_TRACE` — Báo cáo có 69 số liệu trong bảng nhưng bài nộp không có output để đối chiếu (notebook đã chạy, results.json/csv, log).
  - 💡 Commit notebook đã chạy (có output) hoặc file kết quả (`results.json`, `ablation_results.json`) do code sinh ra — mọi con số trong báo cáo phải truy vết được.
  - ⚖️ Nếu số liệu bịa đặt: Phần IV.5 — sao chép/bịa số liệu/trích dẫn ma: hủy kết quả dự án (0 điểm) và chuyển Hội đồng Kỷ luật.
- ✅ **Không sao chép bài nhóm khác / code minh họa công khai** `I.SIMILARITY` — So khớp với 1 nguồn; trùng cao nhất 0%.
- 👤 **Bằng chứng đóng góp của từng thành viên (Zero Freerider)** `I.CONTRIBUTION` — 56 commit, 1 tác giả commit / 1 thành viên.
- ➖ **Nộp đúng hạn** `I.DEADLINE` — Không cung cấp `--deadline`.

## 5. 💡 Phương án nâng cao chất lượng

### Tầng 1 — Sửa ngay (đang ở mức “Cần cải thiện” hoặc dính chính sách trừ điểm)

1. **README.md tóm tắt bài làm đã điền (không còn nội dung mẫu)** (quan trọng) — Thay toàn bộ phần trong ngoặc bằng thông tin thật của nhóm.
2. **Chia tập ở mức bệnh nhân (patient-level split)** (quan trọng) — Dùng `GroupKFold`/`GroupShuffleSplit(groups=patient_id)` hoặc chia trên danh sách ID bệnh nhân duy nhất; nếu dữ liệu thật sự 1 bản ghi = 1 bệnh nhân, chứng minh bằng assert + nêu trong báo cáo.
3. **Khả năng giải thích (Grad-CAM / SHAP) phù hợp loại dữ liệu** (quan trọng) — Tích hợp LIME hoặc SHAP; trực quan hóa ≥3 ca True Positive và ≥2 ca FP/FN, đối chiếu giải phẫu/sinh lý.
4. **Cấu trúc báo cáo đủ các mục bắt buộc** (quan trọng) — Bổ sung các mục còn thiếu theo cấu trúc IMRAD; mỗi mục có tiêu đề rõ ràng.

### Tầng 2 — Nâng lên mức “Xuất sắc” của rubric

1. **Có assert tự động chứng minh Train ∩ Test = ∅ (theo patient_id)** — Thêm: `assert set(train.patient_id).isdisjoint(set(test.patient_id))` ngay sau bước chia — đây là yêu cầu mức Xuất sắc của tiêu chí Zero-Leakage (8 đ).
2. **Kỹ thuật huấn luyện & kiểm soát quá khớp** — Dùng Early Stopping trên Val loss, Dropout/Weight decay (DL) hoặc CV + giới hạn độ sâu (ML cổ điển); vẽ đường cong Train/Val để chứng minh không quá khớp.
3. **Tuyên bố sử dụng AI (mục Disclosure + docs/ai_disclosure_log.md)** — Khai báo: tên công cụ AI, mục đích sử dụng cụ thể, và tuyên bố nhóm chịu trách nhiệm 100% nội dung (Phần VII của Khung quản lý).
4. **Số liệu báo cáo truy vết được tới output thực của code** — Commit notebook đã chạy (có output) hoặc file kết quả (`results.json`, `ablation_results.json`) do code sinh ra — mọi con số trong báo cáo phải truy vết được.
5. **submission.json khớp tên thư mục và ngân hàng đề tài** — Đồng bộ tên thư mục và các trường trong `submission.json`.
6. **Thành viên ghi bằng MSSV (không dùng họ tên thật)** — Kiểm tra lại `members` trong `submission.json`.
7. **Scaler/Imputer/Feature selection chỉ fit trên Train** — Chia tập TRƯỚC, rồi `fit`/`fit_transform` chỉ trên Train và `transform` cho Val/Test; tốt nhất gói vào `sklearn.pipeline.Pipeline` để CV tự cô lập. Nếu bước fit chỉ phục vụ trực quan hóa EDA (vd PCA), tách hẳn khỏi pipeline mô hình và ghi chú rõ.
8. **Theo dõi huấn luyện (W&B / TensorBoard)** — Tích hợp Weights & Biases/TensorBoard và dán link dashboard công khai vào README.
9. **Định dạng bài báo chuẩn IEEE (Overleaf IEEEtran / Markdown đủ Abstract + Index Terms)** — Viết trên Overleaf template IEEEtran (conference) — bảng/hình theo chuẩn xuất bản.
10. **Trích dẫn truy vết được (citekey ∈ .bib, DOI có thật)** — Nộp `references.bib` có trường `doi` cho mọi mục; kiểm tra bằng `--online` (Crossref).

### Tầng 3 — Vượt rubric, hướng tới bài báo khoa học (chọn 2–3 hướng phù hợp)

1. **SHAP sâu hơn: dependence plot & độ ổn định** — Vẽ SHAP dependence plot cho 2–3 đặc trưng quan trọng nhất, đối chiếu ngưỡng sinh lý/lâm sàng; kiểm tra xếp hạng đặc trưng có ổn định qua các fold CV hay không.
2. **Model Card cho mô hình** — 1 trang mô tả: mục đích sử dụng dự kiến, dữ liệu huấn luyện, hiệu năng theo nhóm con, hạn chế, cảnh báo “chỉ phục vụ nghiên cứu — không dùng chẩn đoán”.
3. **Unit test tự động cho bất biến chống rò rỉ** — pytest kiểm tra: tập bệnh nhân Train ∩ Test = ∅, scaler/imputer chỉ fit trên Train, SMOTE không chạm Test — chạy bằng GitHub Actions trong repo nhóm mỗi lần push.
4. **Tối ưu siêu tham số có hệ thống** — Optuna/Bayesian search trên tập Validation (không bao giờ trên Test), log mọi trial lên W&B; báo cáo không gian tìm kiếm và cấu hình tốt nhất. *(Tham khảo: Chương 7 — Tinh chỉnh siêu tham số)*
5. **Demo tương tác cho buổi bảo vệ** — Gradio/Streamlit nhận 1 mẫu đầu vào → dự đoán + giải thích XAI, kèm cảnh báo “chỉ phục vụ nghiên cứu”; chỉ dùng dữ liệu công khai/mô phỏng.
6. **Ý kiến chuyên gia lâm sàng cho ca lỗi** — Nhờ bác sĩ/chuyên gia xem 10–20 ca dự đoán sai kèm XAI, ghi nhận mức đồng thuận và đưa nhận định vào mục Thảo luận.

## 6. Dành cho giảng viên/TA

**Cần đánh giá thủ công:**

- [ ] Kỷ luật Git: nhánh gd1–gd7, commit chuẩn, Issue báo cáo tuần — 56 commit chạm thư mục, 0/56 đúng chuẩn `<type>(<scope>): <subject>`; chưa khai báo `repo_link_optional`
- [ ] PR nghiệm thu đúng mẫu, có Biomedical Reproducibility Checklist — Kiểm tra mô tả PR (mẫu `.github/PULL_REQUEST_TEMPLATE.md`).
- [ ] Mô hình đề xuất có căn cứ (khác baseline) — 4 mô hình, 0 kiến trúc tự định nghĩa; tính sáng tạo/căn cứ khoa học do GV đánh giá (10 đ).
- [ ] XAI theo ca: ≥3 TP + ≥2 FP/FN, đối chiếu giải phẫu/sinh lý — GV kiểm tra số ca và mức khớp kiến thức lâm sàng. Có nhắc tới TP/FP/FN trong báo cáo.
- [ ] Vấn đáp phản biện (mọi thành viên trả lời) — Đánh giá tại buổi bảo vệ — xem câu hỏi gợi ý ở cuối báo cáo.
- [ ] Bằng chứng đóng góp của từng thành viên (Zero Freerider) — 56 commit, 1 tác giả commit / 1 thành viên.

**Câu hỏi vấn đáp gợi ý** (dựa trên kỹ thuật nhóm đã dùng):

1. Vì sao chỉ được `fit` scaler trên tập Train? Nếu fit trên toàn bộ dữ liệu thì độ đo nào bị thổi phồng và vì sao?
2. Với tỷ lệ dương tính trong dữ liệu của nhóm, PR-AUC hay ROC-AUC phản ánh tốt hơn hiệu năng lâm sàng? Vì sao?
3. 95% CI bootstrap của nhóm được tính với bao nhiêu lần lặp, lấy mẫu lại ở mức bản ghi hay bệnh nhân? Khác biệt giữa hai cách là gì?
4. Chuyển hệ số Logistic Regression thành Odds Ratio thế nào? Diễn giải OR của 1 đặc trưng trong mô hình của nhóm.
5. Mô hình AUC cao nhưng calibration kém gây hậu quả gì khi bác sĩ dùng xác suất dự báo?
6. Nhóm xử lý mất cân bằng nhãn bằng cách nào, và vì sao chọn cách đó thay vì các phương án khác?

**Ghi chú của công cụ:**

- Không đọc được nội dung PDF `Group 15 - Final report.pdf` (máy thiếu `pdftotext`/poppler-utils).
- Không đọc được nội dung PDF `kiem_tra_lan_1.pdf` (máy thiếu `pdftotext`/poppler-utils).
