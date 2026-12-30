# Bài kiểm tra lần 3 — N15 — te_nga_ddi_ai
- Fork: https://github.com/TrMinh31/hmyt-project/tree/gd6-evaluation-xai · Nhánh: <gd6-evaluation-xai | gd7-ieee-paper>
- Thành viên (MSSV hoặc alias) và vai trò:
  + 202414856: Quản lí phát triển code, nghiên cứu lí thuyết ML. Phụ trách report word.
  + 202414831: Phân tích tổng hợp y văn, thực hiện data analysis và debug. Phụ trách report slide.
- SHA nộp KT2: <27eb7122d1f237688093ae15f971ca2b623e8ad3> · Link KT1 trên Drive: https://drive.google.com/drive/folders/18Qcc4Xf4UjB-99VeBIu1YrKjrUeBxH6H

## 0. Nối Bài kiểm tra 1 và 2
### 0.1. Truy vết cam kết
| Cam kết | Nguồn (KT1 mục… / KT2 mục…) | Nội dung đã cam kết | Hiện trạng | Bằng chứng |
|---|---|---|---|---|
| Bài toán (quần thể, X, Y) | KT1 Phần I |Dự báo nguy cơ ngã từ tương tác thuốc–thuốc ở người dùng nhiều thuốc|Quần thể, X và Y giữ đúng. Quần thể: người Hoa Kỳ ≥ 40 tuổi, NHANES 2001–2002, n = 3.471. X: tuổi, giới, số thuốc, 15 cờ lớp FRID, tiền sử té ngã (hạn chế 12 tháng trước T0)|train_fall_model.py - FEATURES; pair_interactions.csv; ablation_study.csv - drug-class pair terms|
| Metric chính + lý do FP/FN | KT1 Phần I | |Đã hoàn thành. Metric chính ROC-AUC = 0,7460 (sd 0,0030). Phụ: PR-AUC 0,1961; Brier 0,0666 so với tham chiếu 0,0703; BSS +0,052. Lý do FP/FN: ngưỡng đặt ở độ nhạy 80 % — chấp nhận dương tính giả để tránh bỏ sót.|calibration_metrics.csv, threshold_results.csv|
| Gap G1 | KT1 II.2 / KT2 A3 |Các mô hình hiện có chưa xử lý tương tác thuốc–thuốc / gánh nặng đa dược|Không cặp thuốc nào có ý nghĩa sau hiệu chỉnh Bonferroni.|pair_interactions.csv; model_benchmark.csv|
| Baseline | KT1 II.2 |liu2025predicting|Đã làm, kết quả bất lợi cho mô hình đầy đủ. Baseline nhân khẩu học (tuổi + giới) = 0,6876. Thêm chỉ số lượng thuốc → 0,7389. Thêm cả 15 cờ lớp -> 0,7459, tức + 0,0070 và nằm trong nhiễu|Thang baseline đầy đủ ở bảng dưới. ablation_study.csv dòng - ALL drug classes|
| Cách chia tập / leakage | KT1 Phần IV |5 fold có lặp|Hoàn thành một phần — còn 1 rò rỉ đã biết, đã định lượng, chưa sửa. StratifiedKFold 5 fold có lặp (5×5 mô hình chính, 10×5 ablation, 3×5 benchmark). Chuẩn hóa nằm trong Pipeline nên fit riêng từng fold.|train_fall_model.py:62 (thr[np.where(tpr >= args.recall_target)[0][0]]).|
| Giảm nguy cơ PROBAST+AI | KT2 C3 |Kiểm định ngoại vi trên cohort có thứ tự thời gian, ước lượng có trọng số khảo sát, hiệu chỉnh bệnh đồng mắc|Việc đã làm từ KT2 tới nay là đo đạc, không phải giảm nguy cơ|§E2. Đã làm: định lượng rò rỉ ngưỡng, KTC bootstrap 1.000 lần cho ΔAUC, xác nhận tái lập|
### 0.2. Sổ thay đổi và đính chính
| # | Thay đổi / đính chính | So với (KT1/KT2, mục) | Lý do | Bằng chứng (SHA, file) |
|---|---|---|---|---|
|1| Thay đổi bộ dữ liệu từ MIMIC-IV DEMO sang NHANES|KT1 III.1/KT2 C1|Bộ dữ liệu MIMIC-IV DEMO không đủ để luyện ML, bộ dữ liệu đầy đủ MIMIC-IV không truy cập được|Dataset|
|2| Thay đổi vai trò và phụ trách của các thành viên|KT2| Linh hoạt vai trò giữa thành viên, giúp 2 người có góc nhìn và sự hiểu biết bao quát hơn về dự án.|KT3|
|3| Ngưng áp dụng chỉ số ACB làm thang đo chính trong dự đoán nguy cơ té ngã bằng đa dược trị|KT1 I.1|Vẫn giữ lại công thức tính ACB từ các loại thuốc, nhưng điểm ACB không có quan hệ sâu sắc với nguy cơ té ngã -> Chỉ sử dụng làm một thông số tham khảo.|train_fall_model.py; acb_score.py|
## A. Pipeline end-to-end và tái lập
### A1. Bản đồ pipeline
(chèn sơ đồ Mermaid ở đây)
| Bước | Script / notebook | Đầu vào | Đầu ra (file, checksum) | Nhánh | Phụ trách |
|---|---|---|---|---|---|
|Dữ liệu gốc|---|CDC/NCHS|DEMO_B.xpt; BAQ_B.xpt; RXQ_RX_B.xpt|---|Đạt|
|Làm sạch + đặc trưng + thống kê|nhanes_pipeline.py|3 file .xpt|nhanes_model_dataset.csv; class_associations.csv; pair_interactions.csv|---|Minh|
|Phân tích khám phá|nhanes_eda.py|3 file .xpt|6 bảng CSV + 6 hình PNG trong eda_output/|---|Đạt|
|So sánh 7 mô hình|model_benchmark.py|3 file .xpt|model_benchmark.csv|---|Minh|
|Huấn luyện mô hình cuối|train_fall_model.py|3 file .xpt|fall_risk_model.joblib|---|Minh|
|Hiệu chuẩn|calibration_check.py|3 file .xpt|calibration_metrics.csv; calibration_curve.png	|---|Đạt|
|Chọn ngưỡng|threshold_tuning.py|3 file .xpt|threshold_results.csv|---|Đạt|
|Luật hard-stop|hard_stops.py|Danh sách thuốc|hard_stop_log.csv|---|Đạt|		
|Chương trình dự đoán|predict_fall_risk.py|.joblib + nhập liệu|_predictions.csv|---|Minh|
### A2. Điểm kiểm soát
| Bước phụ thuộc dữ liệu | Fit trên tập nào | file:dòng |
|---|---|---|
|StandardScaler (chuẩn hoá)|Chỉ fit trên phần train của từng fold, qua make_pipeline|train_fall_model.py:52, :57–58|
|Hệ số hồi quy logistic|Từng fold train (CV); mô hình cuối fit lại trên toàn bộ sau khi đã đo|train_fall_model.py:58, :87|
|Ngưỡng nguy cơ cao (0.054)|Dự đoán out-of-fold của toàn bộ tập|train_fall_model.py:61–62|
|Ngưỡng (bản kiểm chứng)|Chọn trên 75% train, áp dụng lên 25% test chưa dùng|threshold_tuning.py:88–98, :102–103|
|Lọc cặp thuốc min_count=10|Toàn bộ dữ liệu, không nhìn nhãn → không rò rỉ|nhanes_pipeline.py:189–196|
|Trọng số khảo sát|Quy tắc cố định của NCHS, không ước lượng từ dữ liệu|nhanes_pipeline.py:134–141|
- assert không trùng ID (file:dòng): nhanes_pipeline.py:205 — assert df.SEQN.is_unique. Kèm theo: :204 (tuổi trong khoảng 40–85), :207 (kiểm tra skip pattern BAQ010/BAQ020C), :141 (không thiếu trọng số).
- T0 và các biến có tại T0: T0 = thời điểm phỏng vấn tại nhà (một lần duy nhất). Có tại T0: tuổi, giới (DEMO_B); thuốc kê đơn dùng trong 30 ngày trước T0 (RXQ_RX_B); 15 lớp FRID và n_rx suy ra từ đó.
- Ngưỡng quyết định chọn trên tập nào (file:dòng): train_fall_model.py:61–62
### A3. Tái lập từ clone sạch
- Lệnh tái lập:
  pip install numpy pandas scikit-learn statsmodels matplotlib joblib xgboost interpret
  python nhanes_pipeline.py   --data nhanes      
  python nhanes_eda.py        --data nhanes      
  python train_fall_model.py  --data nhanes      # -> fall_risk_model.joblib
  python calibration_check.py                    
  python threshold_tuning.py  --data nhanes      
  python ablation_study.py    --data nhanes
  python acb_score.py         --data nhanes    
  python model_benchmark.py                      
  python predict_fall_risk.py                    
- Môi trường (Python, requirements, seed, phần cứng, thời gian chạy): Python 3.13.18. Requirement: numpy / pandas / scikit-learn	2.5.3 / 3.0.5 / 1.9.1, scipy / statsmodels / joblib	1.18.1 / 0.15.0 / 1.6.0. Seed: Cố định trong code: random_state=0…4 (train_fall_model.py:56–57), random_state=0…2 (model_benchmark.py). Không có seed truyền qua dòng lệnh. Phần cứng:	2 nhân CPU, 7 GB RAM, không GPU. Tổng thời gian chạy: 88 giây cho cả 7 script

| Chỉ số | KT2 B1 | Báo cáo hiện tại | Chạy lại (24/12, SHA) | Chênh lệch và lý do |
|---|---|---|---|---|
|n / số ca ngã|---|3.471 / 264|3.471 / 264|Khớp|
|ROC-AUC (LR L2)|---|0.744|0.745|+0.001 — báo cáo lấy từ model_benchmark.py (3×5 CV); chạy lại lấy từ train_fall_model.py (5×5 CV). Cùng mô hình, khác số lần lặp.|
|Brier|---|0.0667|0.0666|−0.0001 — cùng lý do trên|
|Brier skill score|---|+0.052|+0.052|Khớp|
|Calibration slope|---|0.90|0.90 (benchmark: 0.889)|Khớp. Con số 0.89 trong bảng benchmark là cùng đại lượng với 3 lần lặp.|
|CITL|---|−0.00|−0.00|Khớp|
|Ngưỡng nguy cơ cao|---|0.054|0.054|Khớp|
|Recall tại ngưỡng|---|80%|80% (held-out: 77–88%)|Khớp trên cùng tập|


## B. Review
### B1. Review tự động
- SHA được review: SHA-256 · Ngày chạy: 25/12/2026 · Lệnh: ruff check --select=E,F,W,B,SIM,C4,ARG,PD --ignore=E501 *.py · bandit -r .

| Tiêu chí (M1–M4, FINAL) | 🟢/🟡/🔴 | Ghi chú |
|---|---|---|
|M1 — Lint & bảo mật|🟡|83 cảnh báo ruff, 0 lỗi cú pháp, 0 lỗ hổng bandit mức trung/cao. 62/83 là E402 có chủ đích. Không có cảnh báo nào làm sai kết quả.|
|M2 — Rò rỉ dữ liệu|🟡|Scaler fit đúng trong từng fold; có assert ID duy nhất; không dùng SMOTE/imputer. Nhưng ngưỡng quyết định được chọn và báo cáo trên cùng một tập (LEAK-01).|
|M3 — Tái lập|🟡|Seed cố định, chạy lại 25/12 cho checksum trùng khớp hoàn toàn, 88 giây.|
|M4 — Báo cáo chỉ số|🟡|Có ROC-AUC, PR-AUC, Brier, Sens, Spec, PPV, NPV, ma trận nhầm lẫn, đường hiệu chuẩn. Thiếu F1 và khoảng tin cậy 95%.|
|FINAL|🟡|Đủ chuẩn nộp báo cáo môn học. Chưa đủ chuẩn tái lập để công bố|
### B2. Xử lý phát hiện
| Mã check | Mức (❌/⚠️) | file:dòng | Lỗi thật / dương tính giả | Hành động (SHA sửa / giải trình) | Người xử lý | Kết quả review lại |
|---|---|---|---|---|---|---|
|LEAK-01|⚠️|train_fall_model.py:61–62|Lỗi thật về phương pháp, nhưng dương tính giả về độ chệch. Đo được: ngưỡng chọn trên train, đánh giá trên 25% chưa dùng (10 lần chia) cho recall 81,4% ± 4,6%, cao hơn con số in-sample 80,3%. Độ chệch ≈ 0; vấn đề thật là phương sai lớn (74–88%).|Báo cáo khoảng 74–88% thay vì "80%". Không cần sửa code.|Minh|---|
|SEL-01|⚠️|model_benchmark.py (toàn file)|Lỗi thật. 7 mô hình được so sánh trên cùng một CV rồi chọn L1 làm mô hình cuối → chênh lệch 0,006 AUC nằm trong nhiễu (±0,005).|Ghi rõ "so sánh nội bộ", không tuyên bố L1 vượt trội|Minh|---|	
|B112|⚠️|nhanes_pipeline.py:226|Dương tính giả hiện tại, rủi ro tiềm ẩn. except Exception: continue nuốt lỗi âm thầm → nếu fit thất bại, cặp bị loại lặng lẽ và Bonferroni chia sai. Đã kiểm chứng: 61/61 fit thành công, pair_interactions.csv đúng 61 dòng.|Thay continue bằng ghi log. Bắt buộc sửa trước khi gộp 3 chu kỳ hoặc chuyển sang MIMIC|Minh|---|	
|B023|⚠️|hard_stops.py:147|Dương tính giả. Lambda bắt biến vòng lặp r, nhưng .map() chạy ngay trong vòng lặp. Đã kiểm chứng hai phiên bản cho kết quả giống hệt: 82 / 34 / 15 / 34.|Thêm _r=r để phòng ngừa|Đạt|---|		
|B101 ×5|⚠️|nhanes_pipeline.py:141,204,205,207; fall_pipeline.py:206|Lỗi thật mức nhẹ. Các assert kiểm tra dữ liệu sẽ bị xoá khi chạy python -O.|Chuyển sang if ...: raise ValueError(...)|Minh|---|		
|F401 ×3|⚠️|hard_stops.py:128, nhanes_pipeline.py:17, threshold_tuning.py:29|Lỗi thật (hình thức) — import thừa|ruff check --fix|Minh|---|	
|E402 ×62|⚠️|8 file|Dương tính giả. Do sys.path.insert(0, HERE) bắt buộc chạy trước import nội bộ.|Giải trình + thêm # noqa: E402|Đạt|---|	
|B905/E702/F541/C408/PD009/B007 ×17|⚠️|nhiều vị trí|Hình thức, không ảnh hưởng kết quả|ruff check --fix|Đạt|---|	
### B3. Review nội bộ qua PR
| PR (link) | Tác giả | Reviewer | Nội dung review chính | Commit sửa | Bài học |
|---|---|---|---|---|---|

Không áp dụng — dự án không dùng git; review được thực hiện trực tiếp theo mục B2.
### B4. Biomedical Reproducibility Checklist
| Mục | Đạt / Chưa | Bằng chứng | Kế hoạch nếu Chưa |
|---|---|---|---|
|Dữ liệu được phép dùng; nguồn, phiên bản, link; không định danh|Một phần|NHANES thuộc phạm vi công cộng Hoa Kỳ, đã khử định danh (SEQN chỉ là số thứ tự khảo sát). Nguồn + chu kỳ ghi ở Ch. 2 §I|Thiếu link tải, ngày tải, checksum trong repo. Checksum đã tính ở mục A1 → đưa vào README|
|Chia theo bệnh nhân + assert|Đạt|nhanes_pipeline.py:205 assert df.SEQN.is_unique; mỗi người đúng 1 dòng; StratifiedKFold trên SEQN duy nhất|---|
|Scaler/Imputer/chọn đặc trưng/SMOTE chỉ fit trên Train|Một phần|Scaler: make_pipeline (train_fall_model.py:52). Không dùng imputer (complete-case) hay SMOTE. Lọc cặp min_count=10 không nhìn nhãn → không rò rỉ|Ngưỡng quyết định chọn trên toàn bộ OOF (LEAK-01) → chuyển sang quy trình của threshold_tuning.py|
|Cố định random seed|Đạt|random_state=0–4 (train_fall_model.py:56–57), 0–2 (model_benchmark.py). Chạy lại 25/12: mọi checksum đầu ra trùng khớp|Nên bổ sung tham số --seed dòng lệnh|
|requirements.txt cố định phiên bản; README có lệnh tái lập|Chưa|Cả hai file không tồn tại|Tạo ngay — đã có đủ phiên bản: Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, scipy 1.18.1, statsmodels 0.15.0, joblib 1.6.0|
|Sens, Spec, F1, ROC-AUC, PR-AUC + 95% CI|Một phần|Sens 80,3% · Spec 55,0% · PPV 12,8% · NPV 97,1% · ROC-AUC 0,745 · PR-AUC 0,196 · Brier 0,0666|Thiếu F1 và 95% CI (hiện chỉ có SD qua các lần lặp).Bổ sung bằng bootstrap 1.000 lần|
|XAI + phân tích lỗi|Một phần|XAI có: đóng góp log-odds từng biến cho từng bệnh nhân (predict_fall_risk.py), EBM term importances|Phân tích lỗi chưa có. Cần mô tả 52 ca âm tính giả: tuổi, số thuốc, lớp FRID|
|Số liệu truy vết được tới output|Đạt|Mọi số trong báo cáo đều sinh từ CSV trong output_nhanes/ và eda_output/|---|
|Trích dẫn có trong .bib, DOI đã xác minh|Chưa|Không có file .bib|DOI của 18 tài liệu đã xác minh trực tiếp từ PDF ở lượt trước → sinh references.bib|
|AI Disclosure + docs/ai_disclosure_log.md|Đạt|Đã có khai báo phụ lục Group15_Appendix|---|
### B5. Review lại y văn
- Bài thêm / bỏ giữa KT1 và KT2, lý do:
| # bài | Số liệu trong ma trận | Vị trí trong PDF gốc | Khớp? |
|---|---|---|---|
|Xue 2021|n = 1.764; 545 ca chấn thương do ngã|Tr. 1 (Abstract, Methods + Results); xác nhận lại tr. 2 ("After exclusions, the analytic sample included 1764 participants") và tr. 5 (Bảng 1: "Fall injury (N = 545) / No Fall injury (N = 1219)")|Khớp|
|Gong 2025	n = 109; 76,1% dùng FRID; 59,6% polypharmacy|Tr. 1 (Abstract: "In total, 109 patients were included. At admission, 76.1% were used FRIDs and 59.6% were polypharmacy"); xác nhận lại tr. 2 (Baseline) và tr. 3 (mục Use of FRIDs and polypharmacy)|Khớp|
|Wong 2023|Polypharmacy OR 2,140 (1,190–3,870), p = 0,01|Tr. 1 (Key Results) và tr. 6, bảng hồi quy đa biến: "Polypharmacy (Y/N) 2.140 (1.190; 3.870) 0.012*"|Khớp|
- Cách chọn ngẫu nhiên 3 số liệu: Lập danh sách 19 ô dữ liệu trong ma trận, đánh số 0–18. Chọn bằng random.Random(20261225).sample(range(19), 3), seed = ngày chạy (25/12/2026) để tái lập. Kết quả: chỉ số 2, 8, 12 → P01, P05, P07. Mỗi số liệu được tìm ngược trong file .txt trích từ PDF gốc, ghi số trang và câu chứa nó; chỉ tính khớp khi tìm thấy ở ít nhất 2 vị trí độc lập (abstract + phần kết quả/bảng).
- Kết quả kiểm DOI (--online): Giải mã qua api.crossref.org/works/{doi}. 12/15 resolve thành công và khớp tác giả + năm + tạp chí. Ba DOI không truy vấn được (lỗi 4xx, đã thử lại): Peterson 10.1007/s00228-026-04000-2, Liu 10.3389/fpubh.2025.1628493, Dinh 10.3389/fphar.2020.577747. DOI của cả ba in rõ trong chính PDF nên nhiều khả năng đúng, nhưng phải đánh dấu "chưa xác minh online" trong .bib.
- So sánh với y văn bằng kết quả cuối:
  Kết quả cuối của dự án: ROC-AUC 0,745 · Brier 0,0666 · calibration slope 0,90 · Sens 80,3% · Spec 55,0% · PPV 12,8% · NPV 97,1% · n = 3.471, 264 ca.
- Các điểm không công bằng:
  Định nghĩa kết cục khác nhau theo mức độ nặng.
  Thiết kế khác nhau.
  Khoảng tuổi khác nhau.
  Hệ phân loại thuốc khác nhau.
## C. Quản lý dự án
### C1. Kế hoạch so với thực tế
| Việc | Phụ trách | Mốc | Ngày dự kiến (KT2) | Ngày xong | Bằng chứng | Lệch (ngày) + lý do |
|---|---|---|---|---|---|---|
|Hoàn thành phê duyệt y văn (>=10 bài)|Minh|M1|Tuần 3|Tuần 3|Review paper|Hoàn thành đúng hạn|
|Hoàn tất EDA và tiền xử lí dữ liệu|Đạt|M2|Tuần 6|Tuần 12|nhanes_model_dataset.csv|6 tuần (thay đổi hoàn toàn dataset)|
|Phát triển đánh giá model baseline|Minh + Đạt|M3|Tuần 10|Tuần 12|model.benchmark.py|2 tuần (kết hợp hoàn thành với mục tiêu M4)|
|Hoàn thiện model cuối và tinh chỉnh siêu tham số|Minh|M4|Tuần 12|Tuần 12|train_fall_model.py; fall_risk_model.joblib|Hoàn thành đúng hạn|
|Thí nghiệm cắt bỏ và diễn giải model|Minh + Đạt|M5|Tuần 14|Tuần 15|ablation_study; Group15_Appendix.docx TRIPOD+AI #16|1 tuần (Hoàn thiện cùng report)|
|Đánh giá cuối cùng, hiệu chỉnh, hoàn thiện báo cáo|Đạt|M6|Tuần 15|Tuần 15|calibration_check.py, các report|Hoàn thành đúng hạn|
### C2. Kỷ luật Git
| Nhánh | Có? | SHA cuối |
|---|---|---|
|gd5-proposed-model|Có|f80457794b2a8bdb9a7870c1150c9e074dd4c4c1|
|gd6-evaluation-xai|Có|a2fea9d5db9d048738deb84965da38dcb729dfe7|
- Issue báo cáo tuần: 2 / 15 tuần
- Commit đúng quy ước: …% (lệnh đếm: 35)
- Commit theo thành viên (alias): Minh
### C3. Vai trò và đóng góp
| Vai trò CRediT | MSSV/alias | Sản phẩm chính | Bằng chứng | Khác KT1? |
|---|---|---|---|---|
|Trần Quang Minh|202414856|nhanes.pipeline.py; model_benchmark.py; train_fall_model.py; predict_fall_risk.py|Mục phụ trách, bản đồ pipeline|---|
|Lê Huy Đạt|202414856|nhanes_eda.py; calibration_check.py; threshold_tuning.py; hard_stop.py|Mục phụ trách, bản đồ pipeline|---|
### C4. Rủi ro và nhật ký quyết định
| Rủi ro (KT2 B5) | Điều đã xảy ra | Cách xử lý | Bằng chứng |
|---|---|---|---|
|Dataset (MIMIC-IV DEMO) chỉ ghi nhận 100 record bệnh nhân|Quá ít dữ liệu để train model|Chuyển hoàn toàn sang bộ dữ liệu NHANES (>3000 người)|Dataset|
|Chưa có đầu ra đánh giá model|Không có cách để xác minh hiệu suất model|So sánh hiệu suất giữa các model khác nhau và lựa chọn cho model cuối cùng|model_benchmark.py; train_fall_model.py|
|Không có kết quả cắt bỏ|Khó xác minh được ảnh hưởng của từng đầu vào cho tỉ lệ té ngã|Tiến hành thí nghiệm cắt bỏ, đối chiếu so sánh kết quả cắt bỏ|ablation_study.py|
|Nguồn và định nghĩa high_fall_risk không được ghi nhận trong CSV|Không xác định rõ ràng ngưỡng quyết định nguy cơ cao té ngã|Thêm tính năng phân ngưỡng tỉ lệ nguy cơ té ngã|threshold_tuning.py|
|Công thức cho fall_risk_score chưa được ghi nhận|Không xác định rõ ràng công thức được sử dụng tính điểm té ngã|Liệt công thức tính điểm té ngã rõ ràng trong report|Group 15 - Report.docx|
|Phương pháp tính ACB không được ghi nhận trong dataset được xử lí|Không xác định rõ ràng công thức tính điểm ACB trong chương trình|Lập công thức tính điểm ACB, chỉ giữ lại bảng các thông số, không sử dụng làm kết quả xác định|acb_score.py|


| Ngày | Quyết định | Phương án đã cân nhắc | Lý do chọn | Bằng chứng |
|---|---|---|---|---|
|10/11|Thay đổi hoàn toàn dataset|Chuyển sang bộ dữ liệu NHANES 2001-2002 (n>3000)|Dữ liệu MIMIC-IV DEMO quá ít để sử dụng|Dataset NHANES 2001-2002|
|18/11|Tiến hành so sánh các model khác nhau nhằm lựa chọn model hiệu quả nhất|Đối chiếu 6 model, chọn Logistic Regression L2|ROC-AUC không quá chênh lệnh giữa các model, chọn model dễ sử dụng nhất|model_benchmark.py; train_fall_model.py|
|20/11|Thêm tính năng phân ngưỡng tỉ lệ nguy cơ té ngã|Chọn threshold ở mức 0.054 (default 0.5)|Đẩy Recall lên 80% (kết quả 80.3%)|threshold_tuning.py|
|20/11|Lập công thức tính điểm ACB, chỉ giữ lại bảng các thông số, không sử dụng làm kết quả xác định|Chuyển từ tính nguy cơ té ngã bằng điểm ACB thành tính điểm tỉ lệ thuần|Điểm ACB không quá ảnh hưởng đến kết quả té ngã được ghi nhận|acb_score.py|
|25/11|Tiến hành thí nghiệm cắt bỏ, đối chiếu so sánh kết quả cắt bỏ|---|So sánh mối quan hệ của nhiều thông số khác nhau với điểm té gã|ablation_study.py|
|30/11|Liệt công thức tính điểm té ngã rõ ràng trong report|---|Hoàn thiện đầy đủ methodology|Group 15 - Final Report.docx|
- Rủi ro còn lại đến Final:

## D. Quản lý dữ liệu nghiên cứu
### D1. Vòng đời dữ liệu
| Giai đoạn / lớp ngang | Nhóm đã làm gì | Bằng chứng | Khoảng trống |
|---|---|---|---|
| 1. Lập kế hoạch / DMP | | | |
| 2. Thu thập |Không thu thập dữ liệu mới. Tải 3 file .xpt công khai từ CDC/NCHS. Nhóm không tiếp xúc người tham gia nào|Ch. 2 §I.2; SHA-256 ở Phụ lục A1|Không ghi ngày tải, không lưu URL chính xác, checksum chỉ tính hồi tố ngày 24/12/2026 chứ không phải lúc tải|
| 3. Xử lý và làm sạch |Gộp 3 file trên SEQN; mã hoá kết cục theo skip pattern BAQ010/BAQ020C; loại 107 dòng mã thuốc không dùng được (55555/77777/99999); tách sản phẩm phối hợp thành hoạt chất; làm tròn tuổi (lỗi định dạng 5e-79); loại 15 người thiếu dữ liệu; phân tích complete-case, không nội suy|nhanes_pipeline.py hàm load()/build(); assert tại dòng 141, 204, 205, 207|Nhật ký làm sạch không lưu file. Báo cáo chưa có bảng cohort flow|
| 4. Chuẩn hóa |Tên thuốc do NCHS chuẩn hoá sẵn về tên gốc. Nhóm tự gán 15 lớp FRID bằng danh sách từ khoá; ACB theo thang 2012; luật hard-stop theo Beers 2023|FRID_CLASSES trong nhanes_pipeline.py; ACB trong acb_score.py; hard_stops.py|Không dùng từ vựng chuẩn (Multum / ATC / RxNorm) dù file RXQ_DRUG đã có sẵn phân loại Multum|
| 5. Phân tích và tái lập |11 script Python, seed cố định, chạy lại từ thư mục sạch cho checksum trùng khớp hoàn toàn trong 88 giây|Phụ lục A1 (checksum), A3 (lệnh + môi trường); ablation_study.csv|Không có requirements.txt, không có README, không có quản lý phiên bản|
| 6. FAIR và chia sẻ |Dữ liệu nguồn vốn đã FAIR (CDC công khai). references.bib có 19 entry, 12 DOI đã kiểm online|Phụ lục I.3 (bảng FAIR); references.bib|Mã nguồn và danh sách lớp thuốc chưa công bố. Sản phẩm của nhóm không có DOI|
| 7. Lưu trữ và hủy an toàn |File nằm trong một thư mục phân chia rõ ràng của từng thành viên|Code + Dataset|Hạn chế backup, kho lưu trữ, không thời hạn, không quy trình huỷ. hard_stop_log.csv tích luỹ vô thời hạn, không ai dọn|
| Lớp ngang: quản trị |Thành viên MSSV 202414856 quản trị chính dự án|commit|Quy trình duyệt thay đổi chưa thống nhất|
| Lớp ngang: bảo mật, riêng tư |Dữ liệu NHANES đã khử định danh và công khai → rủi ro bằng không ở mức dữ liệu nguồn|Phụ lục III; SEQN chỉ là số thứ tự khảo sát|Dữ liệu nghiên cứu thì an toàn, nhưng công cụ thì không. Nếu bất kỳ ai chạy chương trình với dữ liệu bệnh nhân thật, file log lập tức trở thành dữ liệu sức khoẻ cá nhân, trong khi không có mã hoá, không kiểm soát truy cập, không thời hạn xoá, và không cảnh báo nào trong code.|
| Lớp ngang: pháp lý, đạo đức |Dữ liệu thuộc phạm vi công cộng Hoa Kỳ|Phụ lục III|Thiếu 4 mục: disclaimer bắt buộc của NCHS; xác nhận Terms of Use của thang ACB (© Regenstrief); giấy phép Multum nếu dùng RXQ_DRUG; nêu phê duyệt của NCHS Ethics Review Board|
| Lớp ngang: Data Steward |Cả hai thành viên đồng chịu trách nhiệm| | |
### D2. DMP rút gọn (≤ 2 trang)
1. Loại dữ liệu:    Đầu vào: DEMO_B.xpt, BAQ_B.xpt, RXQ_RX_B.xpt (NHANES 2001–2002, ~7 MB, định dạng SAS transport)
                    Phái sinh: 1 bảng cấp cá nhân (3.471 × 101), 9 bảng kết quả CSV, 6 hình PNG, 1 mô hình .joblib
                    Nhật ký vận hành: hard_stop_log.csv (sinh khi dùng chương trình dự đoán)
2. Công cụ, phần mềm, mã nguồn: Python 3.13.18 với numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, scipy 1.18.1, statsmodels 0.15.0, joblib 1.6.0, matplotlib; tuỳ chọn xgboost và interpret cho phần so sánh mô hình. 11 script, mỗi script một nhiệm vụ, dùng chung nhanes_pipeline.py làm module.
3. Chuẩn dữ liệu: Dữ liệu: codebook NHANES, khoá liên kết SEQN
                  Báo cáo: TRIPOD+AI; đánh giá sai lệch: PROBAST+AI; trích dẫn: BibTeX
4. Bảo tồn, kho lưu trữ, thời hạn:  Dữ liệu gốc không cần lưu trữ: CDC duy trì vĩnh viễn và miễn phí. Chỉ cần lưu URL, ngày tải và SHA-256.
                                    Mã nguồn + kết quả: repo GitHub riêng tư trong thời gian học, công khai sau khi chấm.
                                    Thời hạn giữ: 5 năm.
5. Truy cập, tái sử dụng, quyền riêng tư: Dữ liệu nguồn: công khai, không hạn chế, không cần thoả thuận sử dụng.
                                          Không có dữ liệu bệnh nhân thật trong bất kỳ giai đoạn nào.
                                          Giới hạn sử dụng: chương trình dự đoán là nguyên mẫu nghiên cứu, chưa kiểm chứng ngoại vi, không được dùng cho quyết định lâm sàng.
                                          Kèm disclaimer của NCHS: mọi phân tích, diễn giải và kết luận thuộc về nhóm tác giả, không thuộc NCHS — cơ quan này chỉ chịu trách nhiệm về dữ liệu gốc.
6. Giám sát thực hiện:
|Kiểm cái gì|Bằng cách nào|
|---|---|
|Checksum dữ liệu nguồn|sha256sum nhanes/*.xpt đối chiếu Phụ lục A1|
|Pipeline tái lập được|Chạy lại từ thư mục sạch, so checksum đầu ra|
|DOI trong .bib còn resolve|curl api.crossref.org/works/{doi}|
|hard_stop_log.csv không chứa dữ liệu thật|Mở xem rồi xoá|
|Số liệu trong báo cáo khớp output|Đối chiếu từng con số với CSV|

### D3. Protocol – DMP – CRF và từ điển dữ liệu
| Vai trò | Tài liệu của nhóm (đường dẫn) |
|---|---|
| Protocol |Không có. Gần nhất là Chương 2 §I (Phương pháp), viết sau khi phân tích xong|
| DMP |Mục D2 ở trên, lập hồi tố 26/12/2026.|
| CRF / bảng biến |CRF: không áp dụng — dữ liệu thứ cấp, nhóm không thu thập dữ liệu mới nên không có phiếu thu thập. Tương đương: codebook NHANES (BAQ_B, DEMO_B, RXQ_RX_B) + từ điển biến bên dưới.|

| Tên biến | Định nghĩa | Kiểu | Đơn vị | Miền giá trị / mã hóa | Có tại T0? | Nguồn (cột/thẻ gốc) | % thiếu |
|---|---|---|---|---|---|---|---|
|fall|Có khó khăn với việc ngã trong 12 tháng qua|nhị phân|—|0 = không, 1 = có|Hồi tưởng 12 th. trước T0|BAQ010 + BAQ020C|0 (sau lọc)|
|age|Tuổi tại thời điểm sàng lọc|liên tục|năm	40–85; 85 = top-code|Có|RIDAGEYR|0|
|male|Giới tính nam|nhị phân|—|0 = nữ, 1 = nam|Có|RIAGENDR (1 = nam)|0|
|n_rx|Số thuốc kê đơn khác nhau dùng trong 1 tháng qua|đếm|thuốc|0–15; trung vị 2; TB 2,40|30 ngày trước T0|RXD240B (đếm nunique)|0|
|weight|Trọng số phỏng vấn mẫu đầy đủ|liên tục|—|> 0|Có|WTINT2YR|0|
|rx_use|Có dùng thuốc kê đơn trong 1 tháng qua|nhị phân|—|1 = có, 2 = không (7/9 → loại)|30 ngày trước T0|RXD030|0 (sau lọc)|
|cycle|Chu kỳ khảo sát|chuỗi|—|"2001-2002"|—|Tên file nguồn|0|
|BAQ060C|Tự báo mất thăng bằng do thuốc|phân loại|—|3 = do dùng thuốc|Hồi tưởng|BAQ060C|96,2 % — thiếu theo thiết kế|
### D4. Truy vết nguồn gốc
- Sơ đồ luồng số lượng (n bệnh nhân / n mẫu):
|Bước|n|Mất|Lí do|
|---|---|---|---|
|Toàn bộ người tham gia NHANES 2001–2002|11.039|||
|Tuổi ≥ 40|3.486|−7.553|Bộ câu hỏi thăng bằng chỉ hỏi người 40+|
|Trả lời bộ câu hỏi thăng bằng|3.486|0|Trùng khít với tiêu chí tuổi|
|Biết kết cục ngã|3.477|−9|4 thiếu BAQ010 + 3 trả lời 7/9 + 2 BAQ020C 7/9|
|Biết tình trạng dùng thuốc (cỡ mẫu phân tích)|3.471|−6|RXD030 = 7/9 hoặc thiếu|
|Số ca ngã|264 (7,6 %)||5,7 % sau hiệu chỉnh trọng số|
- Phiên bản + checksum (so với KT2 C1):
|File|SHA-256|
|---|---|
|DEMO_B.xpt|6458dc2307cee244ab6ba26f70ec78c7b842ffc68e668bc43f0ab6b9737937d9|
|BAQ_B.xpt|1b2df48cc8d48074ba9a29cc15323ed8981843be78d0f34db4095cf40e8d4d84|
|RXQ_RX_B.xpt|221450bde49dbcf22383b7d9df04bf9beddb62e4e363fb4ff7c63e484129ef40|

| Quyết định làm sạch | Số mẫu bị ảnh hưởng | file:dòng | Lý do |
|---|---|---|---|
|Làm tròn tuổi (SAS lưu số 0 thành ~5e-79)|569 người|nhanes_pipeline.py:131|Lỗi định dạng SAS transport; không làm tròn thì lọc tuổi sai|
|Mã kết cục theo skip pattern|3.486 → 3.477|nhanes_pipeline.py:145|BAQ020C chỉ hỏi khi BAQ010 = 1; coi thiếu là "không ngã" sẽ gán sai 2.564 người|
|Loại mã thuốc 55555/77777/99999|107 dòng / 60 người trong cohort|nhanes_pipeline.py:156–157|Không xác định được hoạt chất → không gán lớp được|
|Tách thuốc phối hợp theo ;|1.328 dòng|nhanes_pipeline.py:81–82|NCHS liệt kê hoạt chất theo thứ tự ABC, ngăn bằng ;|
|Loại người không rõ tình trạng dùng thuốc|6 người|nhanes_pipeline.py:176|RXD030 = 7/9 → không phân biệt được "không dùng" với "không biết"|
|Loại vestibular_suppressant khỏi mô hình|29 người mang cờ này|nhanes_pipeline.py:76|Meclizine/dimenhydrinate được kê để điều trị chóng mặt → nhân quả ngược|
|Trọng số: dùng WTINT2YR, không dùng WTINT4YR|toàn bộ 3.471|nhanes_pipeline.py:135–140|Quy tắc NCHS: trọng số 4 năm chỉ hợp lệ khi có cả 1999–2000 và 2001–2002|
### D5. Lỗi thượng nguồn
- Lỗi: Mã nguồn áp dụng trọng số 4 năm (WTINT4YR) cho bất kỳ tổ hợp nào có từ 2 chu kỳ trở lên. Theo quy tắc NCHS, trọng số 4 năm chỉ hợp lệ khi tập dữ liệu chứa đồng thời 1999–2000 và 2001–2002. Nếu ai đó gộp 2001–2002 với 2003–2004, mọi con số có trọng số — bao gồm tỷ lệ ngã 5,7 % — đều sai.
- Phát hiện ở đâu, khi nào: Trong đợt tự kiểm tra tháng 12/2026, khi rà lại build() đối chiếu với NHANES Analytic Guidelines. Không phải do test phát hiện — dự án không có test nào.
- Gốc ở giai đoạn: Giai đoạn 1 (lập kế hoạch). Quy tắc này nằm sẵn trong tài liệu cdc_21305_DS1.pdf mà nhóm đã tải về nhưng chỉ đọc sau khi code đã chạy.
- Chi phí sửa: Nhỏ về mặt kỹ thuật — 6 dòng code, chạy lại 88 giây. Nhưng để chắc chắn phải rà lại toàn bộ con số có trọng số trong báo cáo.
- Mục DMP lẽ ra đã chặn: Mục 3 (Chuẩn dữ liệu) — nếu DMP buộc ghi "trước khi viết code, đọc và tóm tắt tài liệu phân tích chính thức của nguồn dữ liệu; liệt kê mọi quy tắc về trọng số, mã đặc biệt và skip pattern", lỗi này không thể xảy ra.

## E. Tổng hợp và tự thẩm định
### E1. Chuỗi lập luận
| Câu hỏi (KT1) | Gap | Phương pháp | Kết quả (metric chính, 95% CI) | Hạn chế |
|---|---|---|---|---|
|Cần có hệ thống hỗ trợ quyết định dự đoán tích hợp. Các nghiên cứu hiện có cho thấy mối liên hệ giữa các yếu tố liên quan đến thuốc và té ngã, nhưng cần nghiên cứu thêm để đánh giá khả năng dự đoán bằng máy học tích hợp kết hợp với phát hiện tương tác thuốc dựa trên quy tắc.|Tất cả những model học máy dự đoán dùng tổ hợp thuốc, chưa model nòa tích hợp rule-based hard-stop|Cài đặt hard-stop dành cho những tổ hợp thuốc nguy hiểm|BEERS_3PLUS_CNS loại 251 người; OPIOID_BENZODIAZEPINE 120 người; OPIOID_GABAPENTINOID 43 người; BEERS_2PLUS_ANTICHOLINERGIC 95 người|Không thể bao quát tất cả tổ hợp thuốc nguy hiểm|
|Đánh giá rủi ro liên quan đến thuốc còn chưa đầy đủ.|Các phương pháp hiện tại thường đánh giá riêng biệt tình trạng sử dụng nhiều thuốc (polypharmacy), các thuốc gây nguy cơ té ngã (FRIDs) hoặc gánh nặng kháng cholinergic (ACB).|Tích hợp các khía cạnh này cùng với các tương tác thuốc-thuốc có ý nghĩa lâm sàng.|15 class thuốc khác nhau ghép thành vô số các tổ hợp thuốc (theo cặp), so sánh nguy cơ té ngã giữa các tổ hợp|Do tính hạn chế của bộ dữ liệu, chỉ có thể đưa kết luận từ các tổ hợp thuốc thay vì trực tiếp dự đoán nguy cơ té ngã|

- Kết quả có trả lời câu hỏi lâm sàng ở KT1 không: Có, đã tìm cách để tích hợp rule-based hard-stop vào model ML phân tích dựa trên tổ hợp thuốc-thuốc và đa dược trị.
### E2. PROBAST+AI lần 2
| Miền | Nguy cơ ở KT2 | Nguy cơ hiện nay | Lý do thay đổi | Bằng chứng |
|---|---|---|---|---|
| Người tham gia và nguồn dữ liệu |Cao|Thấp|Nguồn dữ liệu thay đổi từ MIMIC-IV DEMO thành NHANES với số người tham gia cao hơn, hiệu dụng cho ML hơn|Dataset|
| Biến dự báo |Cao|Cao||nhanes_pipeline.py:157 mâu thuẫn codebook RXQ — mã 55555 được NCHS tính là một đơn thuốc nhưng bị loại khỏi n_rx. Codebook xác nhận file RXQ_DRUG có sẵn phân loại Multum nhưng không dùng. Ablation: bỏ 9 lớp không-CNS làm AUC tăng 0,7459 → 0,7546 (Δ +0,0087; KTC 95 % +0,0018 đến +0,0122) — tức gần một nửa bộ biến lớp là nhiễu đo được|
| Kết cục |Cao|Cao|Mức không đổi nhưng bản chất vấn đề nay rõ hơn nhiều sau khi đối chiếu câu hỏi gốc|Codebook BAQ_B: BAQ.010 hỏi "Trong 12 tháng qua, {ông/bà} có bị chóng mặt, khó khăn về thăng bằng hoặc khó khăn với việc ngã không?"; BAQ020C là "khó khăn với việc ngã".|
| Phân tích |---|Cao|Ba phê phán cụ thể đã được giải quyết bằng số liệu, nhưng hai yếu tố quyết định mức xếp hạng thì không đổi. Mức tổng không thể hạ|Đã cải thiện: Rò rỉ ngưỡng được định lượng — recall trên tập giữ lại 81,4 % ± 4,6 % so với 80,3 % trong mẫu (threshold_tuning.py); AUC nay có KTC bootstrap 1.000 lần (ablation_study.csv); tái lập xác nhận — chạy lại từ thư mục sạch cho checksum trùng khớp, 88 giây. Chưa đổi: không hiệu chỉnh thiết kế mẫu phức hợp trong mọi hồi quy; không có kiểm định ngoại vi.|
### E3. Ba điểm yếu lớn nhất
| # | Điểm yếu | Bằng chứng | Ảnh hưởng tới kết luận | Sửa trước Final? |
|---|---|---|---|---|
|1|Phơi nhiễm không xảy ra trước kết cục. Thuốc đo trong 1 tháng trước phỏng vấn; ngã hỏi trong 12 tháng trước phỏng vấn.|Codebook RXQ: "In the past month…"; codebook BAQ: "During the past 12 months…".|Nghiêm trọng nhất. Mọi tỷ số odds trong báo cáo (antiepileptic 3,02; antipsychotic 2,69; benzodiazepine 2,26) chỉ là liên hệ, không phải dự báo cũng không phải nhân quả.|Không sửa được — đây là bản chất dữ liệu. Phải nêu rõ trong mục Hạn chế|
|2|Kết cục là tự báo "khó khăn với việc ngã", không phải số lần ngã. Lại bị chặn sau một câu hỏi gộp chung chóng mặt + thăng bằng + ngã|Nguyên văn BAQ.010 và BAQ020C ở bảng E2. Skip pattern: 2.564/3.486 người không bao giờ được hỏi BAQ020C|Mô hình không dự báo "ngã" — nó dự báo "tự nhận có vấn đề với việc ngã". Điều này có thể thổi phồng các OR theo hướng không ước lượng được.|Không sửa được. Phải đổi cách gọi kết cục xuyên suốt báo cáo.|
|3|Không có kiểm định ngoại vi. Toàn bộ 0,745 đến từ cross-validation nội bộ trên cùng một chu kỳ 2001–2002|PROBAST nhánh đánh giá mục 1.1 chấm N. So sánh trực tiếp: Dinh 2023 báo c-statistic 0,73 nội bộ nhưng 0,63 ngoại vi - tụt 0,10|Lớn. Câu "hiệu năng tương đương Gagnon 2026 (0,722–0,736)" chỉ đúng trong mẫu. Nếu áp dụng cùng mức tụt như Dinh, mô hình này rơi về ~0,65, tức gần như mất giá trị phân biệt|Tải DEMO_C, BAQ_C, RXQ_RX_C (chu kỳ 2003–2004) và dùng làm tập kiểm định theo thời gian. Pipeline đã hỗ trợ nhiều chu kỳ sẵn (CYCLES, RX_RENAME).|
## F. Khai báo dùng AI
| Công cụ | Dùng cho phần nào | Nhóm đã kiểm chứng lại bằng cách nào |
|---|---|---|
|Claude|Giải thích khái niệm lập trình và cách thức vận hành của model ML. Hỗ trợ Debug, phát hiện và chỉnh sửa lỗi tiềm năng trong lệnh.|Tìm hiểu cách thức vận hành code, chạy chương trình và phân tích lại số liệu|
|ChatGPT|Định vị và tổng hợp y văn nghiên cứu liên quan đến dự án|Xác minh nguồn gốc và phân tích nội dung y văn|
