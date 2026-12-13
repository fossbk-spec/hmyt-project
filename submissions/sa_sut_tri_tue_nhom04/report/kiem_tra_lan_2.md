# Bài kiểm tra lần 2 — Nhóm 4 — Đề tài 3.2 (`sa_sut_tri_tue`)

- **Kho mã nguồn nộp bài (Fork):** `https://github.com/wolfbundau/hmyt-project`
- **Nhánh Pull Request:** `Sa_sut_tri_tue_nhom04` · 
- **Mã đề tài:** `3.2` 
- **Thành viên:**
  - `20233800` — Tổng quan y văn & xác minh DOI qua Crossref (`report/references.bib`), đánh giá tập Test khóa kín / Bootstrap 95% CI / Calibration / TreeSHAP (`src/m4_evaluation.py`), biên soạn Datasheet & tự thẩm định FAIR / TRIPOD+AI / PROBAST+AI.
  - `20233740` — Xây dựng quy trình tích hợp dữ liệu ADNI (`ADNIMERGE2`), kiểm toán đặc trưng & chia tập theo `RID` (`src/m2_*`), phát triển pipeline mô hình đề xuất & các nghiên cứu bóc tách (`src/m3_*`).

- **Tên đề tài & phạm vi:** Xử lý dữ liệu khuyết thang điểm nhận thức và dấu ấn sinh học đa phương thức trong sàng lọc, phân loại ba giai đoạn sa sút trí tuệ (`CN` / `MCI` / `AD`) trên dữ liệu bảng lâm sàng ADNI (*tabular EHR*).

---

## A. Tổng quan Y văn (Literature Review) và Khoảng trống Nghiên cứu

### A1. Chiến lược tìm kiếm và quy trình xác minh chống ảo giác (Zero-Hallucination)

Nhóm thực hiện tìm kiếm có hệ thống trên 4 cơ sở dữ liệu khoa học cho giai đoạn **2020–2026**, kết hợp kiểm tra chéo từng mã DOI trực tiếp qua **Crossref REST API** (`https://api.crossref.org/works/<doi>`):

| Cơ sở dữ liệu | Chuỗi truy vấn (Query) | Khoảng năm | Số kết quả sơ bộ | Số bài giữ lại đưa vào ma trận |
| :--- | :--- | :---: | :---: | :---: |
| **PubMed** | `("missing data" OR imputation) AND (ADNI OR OASIS) AND ("mild cognitive impairment" OR Alzheimer) AND ("machine learning" OR classification)` | 2020–2026 | 68 | 4 |
| **Scopus** | `TITLE-ABS-KEY((imputation OR "missing values") AND ("cognitive" OR multimodal) AND (dementia OR Alzheimer) AND ADNI)` | 2020–2026 | 84 | 3 |
| **IEEE Xplore** | `(imputation OR "missing data") AND ("Alzheimer" OR "dementia") AND ("classification" OR "diagnosis")` | 2020–2026 | 41 | 1 |
| **Google Scholar** | `"data leakage" "Alzheimer" ("subject-level" OR "patient-level") ("ADNI" OR "OASIS") CNN OR tabular` | 2020–2026 | 112 | 2 |

**Tiêu chí sàng lọc và kiểm soát chất lượng trích dẫn:**
- **Tiêu chí chọn:** Tạp chí thuộc nhóm **Q1 hoặc Q2 (SCImago/SJR)** tại năm xuất bản; công bố trong giai đoạn **2020–2026**; sử dụng đoàn hệ ADNI/OASIS/AIBL; giải quyết trực tiếp bài toán xử lý dữ liệu khuyết, hài hòa hóa thang điểm nhận thức hoặc kiểm soát rò rỉ dữ liệu trong phân loại sa sút trí tuệ.
- **Tiêu chí loại:** Bản thảo chưa bình duyệt (*arXiv / bioRxiv / medRxiv preprint*); bài không báo cáo chỉ số định lượng; hoặc mục tài liệu có metadata không khớp DOI trên Crossref. *(Lưu ý minh bạch: khi rà soát tự động bằng Crossref API, nhóm đã phát hiện và loại bỏ 2 mục sai khớp DOI ở bản thảo đầu kỳ, thay thế bằng 2 công trình tạp chí Q2 đã xác minh DOI thật và đối chiếu trực tiếp trên PDF gốc là `@haridas2024` và `@aghili2022` trong [references.bib](references.bib)).*
- **Kiểm tra điều kiện bắt buộc:** 10/10 bài thuộc tạp chí bình duyệt Q1/Q2 (0/10 bài hội nghị $\le 3$; 0 bài preprint arXiv), 100% có khóa BibTeX thật trong [references.bib](references.bib).

### A2. Ma trận y văn (10 công trình tạp chí Q1/Q2 giai đoạn 2020–2026 đã xác minh Crossref)

| # | Công trình & BibTeX key | DOI (đã xác minh Crossref) | Bộ dữ liệu ($N$, nguồn) | Giao thức chia & Phương pháp cốt lõi | Kết quả thực nghiệm chính (kèm vị trí nguồn) | Kiểm định ngoài & XAI | Hạn chế kỹ thuật / Điểm nghẽn |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Chandrasekaran & Xie, 2024 (`@chandrasekaran2024`) | `10.3233/jad-231047` | ADNI ($N = 1.063$ ca MCI; theo dõi dọc `ADAS-Cog 13` & 5 dấu ấn CSF) | Cụm theo bệnh nhân (`RID`); LMM + MICE (50 bộ điền khuyết, Bayesian linear regression & PMM) | Complete-case làm mất $>2/3$ mẫu (còn $n = 301$, p. 9); MICE thu hẹp khoảng tin cậy 95% của hệ số hồi quy và khôi phục ý nghĩa thống kê của `APOE4` (Figs. 4–5, pp. 18–19) | Không kiểm định ngoài; XAI: hệ số LMM & chẩn đoán phân phối phần dư (Figs. 6–8) | Chỉ mô hình hóa hồi quy dọc tham số trên nhóm MCI; chưa đánh giá phân loại đa lớp `CN/MCI/AD` |
| 2 | Aracri, Bianco, Quattrone & Sarica, 2025 (`@aracri2025`) | `10.3390/brainsci15060639` | ADNI (`ADNIMERGE` baseline, $N = 738$: 402 MCI, 336 AD; loại biến khuyết $\ge 80\%$ như `MOCA`, PET) | Chia Train/Test độc lập, **fit điền khuyết chỉ trên Train**, Test giữ ca hoàn chỉnh; 5 Imputers $\times$ RF, LR, SVM | Trên Test: `MICE+LR` đạt `Acc = 0,81`, `F1 = 0,73`, `Rec = 0,76` (Table 6, p. 10); `MICE+RF` đạt `Acc = 0,76`, `F1 = 0,70`, `Rec = 0,79` (Table 5, p. 10); `Median+SVM` đạt `Acc = 0,81`, `F1 = 0,74` (Table 7, p. 11); McNemar RF vs LR $p = 0,0059$ (Table 8, p. 11) | Không kiểm định ngoài; XAI: RF Feature Importance (Fig. 4, p. 12) | Chỉ phân loại nhị phân (MCI vs AD); tập Test chỉ chọn ca đủ biến; vẫn giữ `MMSE`/`CDRSB` làm biến dự báo |
| 3 | Haridas et al., 2024 (`@haridas2024`) | `10.1049/htl2.12091` | ADNI (`ADNIMERGE-3`, $N = 559$: 363 CN, 137 MCI, 59 AD; 224 đặc trưng) | 10-fold CV + SMOTE; chọn đặc trưng (Boruta, L1-LR, AE) + Denoising Autoencoder (DAE) điền khuyết MAR 40%–70% cho `MOTHDEM`, `APOE4`, `CDR` + RF 3 lớp | Tập gốc đủ biến: RF đạt `Acc = 0,85`, `F1 = 0,84` (CN 0,91 / MCI 0,69 / AD 0,85; Sec. 3.3, pp. 456–457); sau điền khuyết MAR 40%–70% bằng DAE duy trì `Acc = 0,71–0,83` (Sec. 3.3, p. 456; Fig. 3, p. 458) | Không kiểm định ngoài; XAI: trọng số lớp ẩn đầu tiên của DAE & Boruta (Table 1, p. 456) | Cỡ mẫu nhỏ ($N = 559$, chỉ 59 ca AD); đưa `CDR` vào tập biến dự báo; chuẩn hóa Min–Max & SMOTE cần khóa chặt theo fold |
| 4 | Aghili, Tabarestani & Adjouadi, 2022 (`@aghili2022`) | `10.1016/j.jneumeth.2022.109582` | ADNI đa phương thức (MRI, PET, CSF, điểm nhận thức lâm sàng) | Chia cấp bệnh nhân; tích hợp xử lý khuyết đa phương thức trong phân loại tiến trình bệnh Alzheimer | Khắc phục suy giảm cỡ mẫu khi ghép nhiều phương thức (MRI/PET/CSF) so với loại bỏ ca khuyết, duy trì độ ổn định phân loại đa lớp trên ADNI | Không kiểm định ngoài; XAI: phân tích đóng góp phương thức | Phụ thuộc các phương thức xâm lấn/chi phí cao (PET, CSF) ít sẵn có ở tuyến sàng lọc ban đầu |
| 5 | McCombe et al., 2022 (`@mccombe2022`) | `10.1109/jbhi.2021.3098511` | ADNI ($N = 1.185$–$1.420$; điểm nhận thức & chức năng, mô phỏng khuyết cực đoan ~48%) | Chia theo chủ thể + LOOCV / 500× Bootstrap CI; Iterative Imputation + giảm chiều đặc trưng + RF, GBDT 3 lớp | Điền khuyết lặp tốc độ cao đạt `ROC-AUC = 0,885–0,896` (khoảng tin cậy chồng lấn với `missForest` nhưng nhanh hơn ~10 lần; pp. 822–825) | Không kiểm định ngoài; XAI: xếp hạng độ quan trọng biến | Đánh giá trên mặt nạ khuyết mô phỏng; thiếu kết hợp đồng thời dấu ấn MRI cấu trúc và kiểu gen `APOE4` |
| 6 | Gasmi et al., 2026 (`@gasmi2026`) | `10.3390/diagnostics16132029` | Dữ liệu bảng dẫn xuất từ ADNI ($N = 1.737$, 362 đặc trưng, 5 lớp) | Chia cố định 1.390 Train / 347 Test (fit tiền xử lý trên Train); đối sánh 16 ML + 11 DL, Ensemble `LightGBM + DNN` & `FedNova` | `LightGBM Acc = 0,8156` ($\kappa = 0,7537$, Table 6); `Ensemble Acc = 0,8213` (Table 7); **nhưng F1 lớp AD $\le 0,21$** do mất cân bằng lớp không trọng số (Table 8) | Không kiểm định ngoài; XAI: không áp dụng (`None`) | Bỏ sót nghiêm trọng lớp thiểu số AD; dùng bản trích xuất thứ cấp và chưa loại biến tiêu chí chẩn đoán |
| 7 | Nguyen et al., 2020 (`@nguyen2020`) | `10.1016/j.neuroimage.2020.117203` | ADNI / TADPOLE ($N = 1.677$ người tham gia theo dõi dọc) | 10-fold CV cấp bệnh nhân; `minimalRNN` kết hợp 3 chiến lược điền khuyết chuỗi thời gian (*forward-fill, linear-fill, model-fill*) | Dự báo đa lớp đạt `mAUC = 0,931`; cơ chế `model-fill` vượt trội các baseline điền tĩnh trên chuỗi khám dọc | Không kiểm định ngoài; XAI: phân tích quỹ đạo trạng thái ẩn theo thời gian | Đòi hỏi chuỗi theo dõi nhiều lần khám, không áp dụng trực tiếp cho bệnh nhân mới đến khám lần đầu (*baseline T0*) |
| 8 | Shishegar et al., 2021 (`@shishegar2021`) | `10.1038/s41598-021-02827-6` | Liên đoàn hệ: AIBL ($N = 1.112$) + ADNI ($N = 1.245$) | Chia tách cấp đoàn hệ; dùng `missForest` nội suy hài hòa hóa chéo các bài test tâm thần kinh bị khuyết theo giao thức | Thang trí nhớ điền khuyết tương quan có ý nghĩa với tải lượng PET Amyloid-$\beta$ ($r = 0,62, p < 0,001$) và bảo toàn khả năng phân biệt nhóm lâm sàng ($p < 0,001$) | Có đối chiếu liên đoàn hệ (AIBL $\leftrightarrow$ ADNI); XAI: `None` | Chỉ dừng ở bước hài hòa hóa biến liên tục, chưa đóng gói thành pipeline phân loại chẩn đoán kèm kiểm định hiệu chuẩn |
| 9 | Wen et al., 2020 (`@wen2020`) | `10.1016/j.media.2020.101694` | ADNI, AIBL, OASIS ($> 3.000$ ca chụp MRI cấu trúc) | Tổng quan hệ thống & tái đánh giá chuẩn hóa giữa chia cấp bệnh nhân (*subject-level*) và chia cấp lát cắt (*slice-level*) | Phát hiện **$> 50\%$ bài báo học sâu bị rò rỉ dữ liệu** (chia nhầm lát cắt/lượt khám hoặc tiền xử lý toàn cục), thổi phồng Accuracy ảo lên $> 95\%$ | Có kiểm định chéo AIBL/OASIS; XAI: bản đồ kích hoạt vùng não | Tập trung vào mạng CNN trên ảnh MRI 2D/3D, chưa khảo sát sâu dữ liệu bảng lâm sàng khuyết thiếu |
| 10 | Yagis et al., 2021 (`@yagis2021`) | `10.1038/s41598-021-01681-w` | ADNI ($N = 818$), OASIS ($N = 416$), PPMI ($N = 384$) | Thực nghiệm đối chứng trực tiếp `Slice-level split` (có rò rỉ) vs `Subject-level split` (sạch) trên 3 kiến trúc 2D CNN | Rò rỉ cấp mẫu làm **tăng ảo Accuracy thêm $+29,0\%$ trên ADNI** ($94,2\%$ giảm xuống $65,2\%$ khi chia sạch theo bệnh nhân) và $+30,1\%$ trên OASIS | Đánh giá độc lập trên 3 bộ dữ liệu; XAI: `None` | Tập trung định lượng sai lệch do rò rỉ trên ảnh MRI, chưa đề xuất pipeline điền khuyết đa phương thức |

*(Ngoài 10 bài tạp chí trên, [references.bib](references.bib) cũng lưu trữ đầy đủ các bài hội nghị có PDF gốc trong kho tài liệu của nhóm như `@dhivyaa2024` [`10.1007/978-3-031-78198-8_18`] và `@aracri2023cbms` [`10.1109/cbms58004.2023.00300`], cùng bộ tài liệu chuẩn mực phương pháp luận FAIR, Datasheet, TRIPOD+AI, PROBAST+AI, Calibration và Sample Size).*

### A3. Tổng hợp Khoảng trống Nghiên cứu (Research Gaps)

| Mã | Mô tả khoảng trống phương pháp luận | Dẫn chứng từ A2 | Giải pháp thiết kế trong dự án của nhóm (`nhom04`) |
| :---: | :--- | :---: | :--- |
| **G1** | **Rò rỉ dữ liệu cấp bệnh nhân và tiền xử lý toàn cục:** Chia dữ liệu không theo định danh bệnh nhân hoặc fit bộ điền khuyết/chuẩn hóa trước khi chia tập làm thổi phồng độ chính xác thêm tới $+29\%$. | #9 (`@wen2020`), #10 (`@yagis2021`) | Chia phân tầng theo `RID` (70/15/15, `seed=42`) kèm lệnh `assert_no_rid_overlap`; đóng gói toàn bộ `Imputer` + `Scaler` + `Encoder` trong `sklearn.pipeline.Pipeline` tuân thủ tuyệt đối **Fit-on-Train-Only**. |
| **G2** | **Ô nhiễm tiêu chí gán nhãn (*Incorporation Bias*):** Nhiều bài phân loại trên dữ liệu bảng ADNI giữ nguyên `MMSE` và `CDR`/`CDRSB` làm đặc trưng đầu vào, tạo suy luận vòng quanh vì đây chính là thang điểm bác sĩ ADNI dùng để định nghĩa nhãn `CN/MCI/AD`. | #2 (`@aracri2025`), #3 (`@haridas2024`), #6 (`@gasmi2026`) | Loại bỏ toàn bộ biến tiêu chí chẩn đoán trực tiếp (`MMSCORE`, `CDRSB`, `CDGLOBAL`, `LIMMTOTAL`, `LDELTOTAL`) khỏi mô hình chính; chạy riêng nhánh Ablation để định lượng mức độ thổi phồng AUC do rò rỉ nhãn ($0,915 \rightarrow 0,972$). |
| **G3** | **Tách rời đánh giá sai số điền khuyết ($Y_1$) và phân loại 3 lớp trên quần thể khuyết thật ($Y_2$):** Các nghiên cứu thường chỉ xét hồi quy liên tục, phân loại 2 lớp, hoặc đánh giá trên tập Test nhỏ đã lọc bỏ hết ca khuyết ($n = 84$), gây *Selection Bias*. | #1 (`@chandrasekaran2024`), #2 (`@aracri2025`), #8 (`@shishegar2021`) | Bảo toàn **100% cỡ mẫu** ($N = 3.485$; Test khóa kín $n = 523$ giữ nguyên cấu trúc khuyết thực tế 42,3% MRI & 21,8% APOE); đánh giá kép cả tầng $Y_1$ (RMSE/MAE với 15% masking) lẫn tầng $Y_2$ (6 chiến lược xử lý khuyết $\times$ phân loại 3 lớp). |
| **G4** | **Bỏ sót lớp thiểu số AD và thiếu kiểm định hiệu chuẩn xác suất (*Calibration*):** Tối ưu hóa Accuracy không trọng số khiến F1 lớp AD tụt xuống $\le 0,21$, trong khi chưa báo cáo đường cong hiệu chuẩn, *Calibration-in-the-large* (CITL) và *Calibration Slope* kèm 95% CI. | #2 (`@aracri2025`), #6 (`@gasmi2026`) | Áp dụng cân bằng trọng số lớp (`class_weight='balanced'`), nâng Độ nhạy AD trên Test lên **87,34%–89,87%**; đồng thời báo cáo đầy đủ **Reliability Diagrams + CITL + Calibration Slope + Brier Score kèm 1.000× Bootstrap 95% CI**, phát hiện tác động dịch chuyển xác suất của trọng số cân bằng. |
| **G5** | **Khuyết theo giao thức nghiên cứu (*Protocol-Induced MAR*):** Ghép đa pha `ADNI1/GO/2/3/4` tạo ra các khối khuyết $>50\%$ do thay đổi đề cương (ví dụ `MoCA` chưa đo ở `ADNI1`), dễ gây méo phân phối (*artificial normalcy*) nếu điền trung bình đơn giản. | #1 (`@chandrasekaran2024`), #2 (`@aracri2025`), #5 (`@mccombe2022`) | Kết hợp điểm nhận thức đồng hiệu chỉnh ADSP-PHC (`Composite_*`), điền khuyết đa biến phi tuyến (`missForest` / `MICE`) từ các biến neo nhân khẩu học và khảo sát cờ chỉ báo giao thức (`_missing_indicator`). |

### A4. Thẩm định chuyên sâu bài báo gần nhất bằng PROBAST+AI (`@moons2025probastai`)

- **Công trình được thẩm định:** Bài số **#2 — Aracri, Bianco, Quattrone & Sarica (2025)** (`@aracri2025`, *Brain Sciences*, 15(6), 639, DOI: `10.3390/brainsci15060639`).
- **Lý do chọn:** Là công trình gần nhất về thiết kế thực nghiệm với đề tài của nhóm (đánh giá 5 phương pháp điền khuyết `Mean`, `Median`, `kNN`, `MICE`, `missForest` kết hợp `Logistic Regression`, `Random Forest`, `SVM` trên dữ liệu đa phương thức ADNI tại thời điểm baseline, fit bộ điền khuyết độc lập trên tập Train). Toàn bộ căn cứ dưới đây được đối chiếu trực tiếp từ file PDF gốc 16 trang.

| Miền PROBAST+AI | Đánh giá Nguy cơ Sai lệch (RoB) | Căn cứ xác thực trực tiếp trong bài báo gốc (`@aracri2025`) |
| :--- | :---: | :--- |
| **1. Người tham gia & Nguồn dữ liệu (Participants)** | **Cao** | Dữ liệu `ADNIMERGE` tải tháng 07/2022 gồm $N = 738$ bệnh nhân baseline (402 MCI, 336 AD), loại hoàn toàn nhóm bình thường `CN` (Sec. 2.2, p. 4). Đặc biệt, **tập Test chỉ giữ lại các bệnh nhân có hồ sơ hoàn chỉnh không khuyết bất kỳ biến nào** ("a clean, independent test set without missing values", Sec. 2.1, p. 3 & Sec. 4, p. 14), khiến tập kiểm thử bị lệch chọn mẫu (*selection bias*) so với quần thể lâm sàng thực tế vốn có khuyết lớn ở PET/MRI. |
| **2. Biến dự báo (Predictors)** | **Cao** | Nhóm tác giả loại các biến khuyết $\ge 80\%$ (`PIB`, `FBB`, `AV45`, `MOCA` — Sec. 2.2, p. 4; Fig. 2, p. 6), nhưng **đưa trực tiếp `CDRSB` và `MMSE` vào tập biến dự báo đầu vào** (Table 1, pp. 4–5; Fig. 4, p. 12 cho thấy `CDRSB` và `LDELTOTAL` chiếm độ quan trọng áp đảo). Ngoài ra có dùng `FDG-PET` và dấu ấn protein xâm lấn/đắt tiền, ít khả thi ở bối cảnh sàng lọc rộng. |
| **3. Kết cục (Outcome)** | **Cao (Incorporation Bias)** | Kết cục là nhãn chẩn đoán lâm sàng `MCI` vs `AD` của ADNI tại baseline (Sec. 2.2, p. 4). Vì quy trình gán nhãn lâm sàng của ADNI sử dụng trực tiếp ngưỡng điểm `MMSE`, `CDR` và `Logical Memory Delayed Recall (LDELTOTAL)`, việc giữ cả 3 biến này trong $X$ gây **sai lệch lồng ghép tiêu chí (*incorporation bias*)**. |
| **4. Phân tích (Analysis)** | **Không rõ đến Cao** | **Điểm mạnh:** Áp dụng điền khuyết chỉ trên tập Train ("Missing data imputation was applied exclusively to the training sets", Sec. 2.1, p. 3), dùng Stratified 5-fold CV trên Train (Sec. 2.5.1, p. 7) và kiểm định McNemar trên Test (Sec. 2.5.2, p. 7; Table 8, p. 11). **Điểm yếu gây RoB:** (i) Tập Test hoàn chỉnh rất nhỏ nên ước lượng dao động lớn và **không báo cáo khoảng tin cậy 95% CI** cho Accuracy/Precision/Recall/F1 trên Test (Tables 5–7, pp. 10–11); (ii) Dù mục 2.5.2 (p. 7) có nêu AUC-ROC nhưng các bảng kết quả Test 5–7 không trình bày giá trị AUC; (iii) **Hoàn toàn không đánh giá hiệu chuẩn xác suất** (không có Brier score, đường cong calibration, CITL hay slope). |

- **Đánh giá tính áp dụng (Applicability) cho đề tài nhóm:** **Cao về khung so sánh thuật toán điền khuyết, Thấp–Trung bình về bối cảnh lâm sàng.** Bài báo khẳng định sự tương tác chặt giữa phương pháp điền khuyết và họ mô hình phân loại (`MICE` ổn định nhất với `LR` và `RF`), nhưng nhóm `nhom04` phải khắc phục 3 hạn chế cốt lõi của bài: mở rộng lên **3 lớp `CN/MCI/AD`** ($N = 3.485$), **loại bỏ hoàn toàn biến tiêu chí chẩn đoán** (`MMSE`, `CDR`, `Logical Memory`), giữ nguyên **100% ca khuyết tự nhiên trên tập Test** ($n = 523$), và bổ sung **Bootstrap 95% CI + Calibration đầy đủ**.

---

## B. Kết quả Thực nghiệm, Hiệu chuẩn Xác suất (Calibration) và Timeline

### B1. Thiết kế Chia tập Chống rò rỉ và Kết quả Phân loại (Validation & Test khóa kín)

- **Quy mô dữ liệu & Chia tập theo bệnh nhân (`RID`):** Từ $N = 3.485$ bệnh nhân duy nhất tại lần khám cơ sở (`CN`: 1.523 [43,70%] · `MCI`: 1.432 [41,09%] · `AD`: 530 [15,21%]), module [src/m2_split.py](../src/m2_split.py) chia phân tầng 2 bước (`StratifiedShuffleSplit`, `SEED = 42`) thành:
  - **Train (70,0%):** $n = 2.439$ (`CN`: 1.066 · `MCI`: 1.002 · `AD`: 371) — dùng để `fit` bộ điền khuyết, chuẩn hóa, mã hóa và mô hình phân loại.
  - **Validation (15,0%):** $n = 523$ (`CN`: 228 · `MCI`: 215 · `AD`: 80) — dùng cho các thí nghiệm đối chứng điền khuyết và 4 nghiên cứu Ablation.
  - **Test khóa kín (15,0%):** $n = 523$ (`CN`: 229 · `MCI`: 215 · `AD`: 79) — giữ nguyên tỷ lệ khuyết tự nhiên, chỉ mở khóa ở Mốc 4.
  - **Kiểm chứng độc lập (`assert_no_rid_overlap`):** `✓ Dữ liệu baseline: mỗi RID xuất hiện đúng 1 lần. ✓ Assert passed: Không có RID nào trùng giữa Train / Val / Test.`
- **Không gian đặc trưng sạch (19 đầu vào):** 17 đặc trưng độc lập tại $T_0$ (5 nhân khẩu học, 7 nhận thức không thuộc tiêu chí gán nhãn trực tiếp, 4 chỉ số cấu trúc não MRI hiệu chỉnh ComBat, 1 biến số lượng alen `APOE4`) + 2 cờ nhị phân chỉ báo khuyết giao thức (`Composite_Language_missing_indicator`, `Composite_Visuospatial_missing_indicator`). Đã loại bỏ hoàn toàn `MMSCORE`, `CDRSB`, `CDGLOBAL`, `LIMMTOTAL`, `LDELTOTAL`.

**Bảng B1a. Hiệu năng 5 mô hình trên tập Validation ($n = 523$, nguồn: [val_metrics_comparison.csv](results/val_metrics_comparison.csv))**

| Mô hình (Pipeline `missForest`) | Accuracy | Macro-F1 | Balanced Acc | ROC-AUC (OvR) | PR-AUC (Macro) | Multiclass Brier ($\downarrow$) | Sens AD / MCI / CN (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** *(Baseline)* | 0,7801 | **0,7766** | **0,8013** | 0,9167 | 0,8510 | 0,1048 | **88,75** / 66,98 / 84,65 |
| **Random Forest** *(Baseline)* | 0,7648 | 0,7577 | 0,7732 | 0,9103 | 0,8429 | 0,1072 | 81,25 / 66,51 / 84,21 |
| **LightGBM** *(Proposed)* | 0,7725 | 0,7618 | 0,7764 | 0,9199 | 0,8641 | 0,1016 | 80,00 / 66,51 / **86,40** |
| **XGBoost** *(Proposed)* | **0,7763** | 0,7696 | 0,7641 | **0,9231** | **0,8686** | **0,0978** | 72,50 / **71,63** / 85,09 |
| **Soft Voting Ensemble** *(Proposed)* | **0,7763** | 0,7676 | 0,7770 | 0,9212 | 0,8644 | 0,1003 | 78,75 / 68,84 / 85,53 |

**Bảng B1b. Hiệu năng 5 mô hình trên tập Test độc lập ($n = 523$) kèm 95% Bootstrap CI (1.000 lần lặp, nguồn: [test_metrics_comparison.csv](results/test_metrics_comparison.csv) & [test_bootstrap_ci_1000.csv](results/test_bootstrap_ci_1000.csv))**

| Mô hình | Accuracy (95% CI) | Macro-F1 (95% CI) | Balanced Acc (95% CI) | ROC-AUC OvR (95% CI) | PR-AUC Macro (95% CI) | Multiclass Brier (95% CI) | Độ nhạy AD (95% CI) | Độ nhạy MCI (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0,7839 `[0,7495–0,8184]` | 0,7797 `[0,7419–0,8163]` | 0,8011 `[0,7646–0,8354]` | 0,9290 `[0,9104–0,9463]` | 0,8793 `[0,8469–0,9103]` | 0,0985 `[0,0866–0,1110]` | 87,34% `[79,75–94,19%]` | 66,51% `[60,27–72,92%]` |
| **Random Forest** | 0,7973 `[0,7610–0,8299]` | 0,7971 `[0,7586–0,8328]` | 0,8066 `[0,7698–0,8429]` | 0,9248 `[0,9059–0,9422]` | 0,8647 `[0,8286–0,8988]` | 0,0982 `[0,0874–0,1096]` | 84,81% `[76,92–92,43%]` | 70,70% `[64,53–76,55%]` |
| **LightGBM** | 0,7992 `[0,7629–0,8356]` | 0,8023 `[0,7641–0,8378]` | **0,8190** `[0,7835–0,8521]` | 0,9307 `[0,9125–0,9472]` | 0,8882 `[0,8564–0,9168]` | 0,0948 `[0,0823–0,1075]` | **89,87%** `[83,13–96,05%]` | 70,23% `[63,96–76,34%]` |
| **XGBoost** | **0,8069** `[0,7725–0,8394]` | **0,8066** `[0,7670–0,8395]` | 0,8036 `[0,7632–0,8397]` | **0,9352** `[0,9174–0,9511]` | **0,8936** `[0,8629–0,9209]` | **0,0894** `[0,0775–0,1014]` | 79,75% `[71,23–88,24%]` | **74,42%** `[68,54–80,60%]` |
| **Voting Ensemble** | 0,8011 `[0,7667–0,8356]` | 0,8021 `[0,7634–0,8378]` | 0,8070 `[0,7674–0,8424]` | 0,9334 `[0,9157–0,9500]` | 0,8875 `[0,8549–0,9159]` | 0,0919 `[0,0808–0,1037]` | 83,54% `[75,34–91,25%]` | 72,09% `[65,71–78,08%]` |

> **Diễn giải thống kê nghiêm ngặt (chốt mô hình theo Validation):** Trên tập Validation (trước khi mở khóa Test), **XGBoost** đứng đầu về khả năng phân biệt tổng thể (`ROC-AUC = 0,9231`, `PR-AUC = 0,8686`, `Brier = 0,0978`), trong khi **Logistic Regression** và **LightGBM** đứng đầu về `Balanced Accuracy` / `Độ nhạy AD` (`80,00%–88,75%`). Khi mở khóa tập Test, thứ tự này được bảo toàn nhất quán (`XGBoost` dẫn đầu `ROC-AUC = 0,9352`, `PR-AUC = 0,8936`, `Brier = 0,0894`; `LightGBM` và `Logistic Regression` dẫn đầu `Độ nhạy AD = 89,87%` và `87,34%` với `NPV AD = 98,14%` và `97,65%`). Tuy nhiên, các khoảng tin cậy 95% của `Macro-F1` chồng lấn nhau đáng kể (bán kính CI $\approx \pm 0,036$), do đó không tuyên bố một mô hình vượt trội tuyệt đối về mặt thống kê mà phân vai theo mục tiêu lâm sàng: ưu tiên **LightGBM / Logistic Regression** ở bước sàng lọc đầu vào (tối thiểu hóa bỏ sót FN), và dùng **XGBoost** khi cần xác suất hậu nghiệm đã hiệu chuẩn tốt và độ đặc hiệu AD cao (`97,07%`, `PPV = 82,89%`).

### B2. Phân tích Hiệu chuẩn Xác suất (Calibration Curve, CITL, Calibration Slope & Brier kèm 95% CI)

Theo hướng dẫn TRIPOD+AI (`@collins2024tripodai`), Van Calster et al. (`@vancalster2019calibration`) và Phụ lục môn học §7.2, chỉ số Brier đơn độc không đủ để kết luận mô hình có hiệu chuẩn tốt. Nhóm đã cài đặt hàm `compute_binary_calibration` trong [src/m4_evaluation.py](../src/m4_evaluation.py#L59-L144) để ước lượng nghiệm chính xác của:
1. **Calibration-in-the-large ($\alpha_{\text{CITL}}$, lý tưởng $= 0$):** Hệ số chặn của mô hình logistic $\text{logit}(P(Y=1)) = \alpha_{\text{CITL}} + 1 \cdot \text{logit}(\hat{p})$ (giải bằng `scipy.optimize.brentq`; $\alpha_{\text{CITL}} < 0$ phản ánh dự đoán xác suất cao hơn tần suất thực tế).
2. **Calibration Slope ($\beta_{\text{slope}}$, lý tưởng $= 1$):** Hệ số góc của hồi quy logistic không phạt $\text{logit}(P(Y=1)) = \alpha_0 + \beta_{\text{slope}} \cdot \text{logit}(\hat{p})$ (giải bằng Newton–Raphson/IRLS; $\beta_{\text{slope}} < 1$ gợi ý quá khớp / xác suất quá cực đoan, $\beta_{\text{slope}} > 1$ gợi ý xác suất dè dặt).
3. **Brier Score & Đường cong hiệu chuẩn (Reliability Diagrams, 8 bin phân vị)** trên cả các lát cắt One-vs-Rest lẫn **2 bài toán nhị phân lâm sàng trọng tâm**: (i) **Phân biệt `AD vs. MCI`** trên tập bệnh nhân suy giảm nhận thức ($n = 294$, đúng gợi ý Phụ lục §7.2), và (ii) **Sàng lọc suy giảm nhận thức `MCI+AD vs. CN`** ($n = 523$).

**Bảng B2. Tổng hợp AUC, Brier Score, Calibration-in-the-large (CITL) và Calibration Slope kèm 95% Bootstrap CI trên tập Test ($n = 523$, nguồn: [test_calibration_ci_1000.csv](results/test_calibration_ci_1000.csv))**

| Bài toán / Lát cắt | Mô hình | ROC-AUC (95% CI) | Brier Score (95% CI) | CITL $\alpha$ (95% CI) *(lý tưởng = 0)* | Calibration Slope $\beta$ (95% CI) *(lý tưởng = 1)* |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1. Phát hiện AD (AD vs. Rest, OvR, $n=523$)** | Logistic Regression | 0,9760 `[0,9612–0,9880]` | 0,0504 `[0,0377–0,0635]` | −1,1534 `[−1,5721; −0,7223]` | 0,9700 `[0,7907–1,3461]` |
| | Random Forest | 0,9705 `[0,9525–0,9864]` | 0,0452 `[0,0337–0,0583]` | −0,5826 `[−0,9368; −0,2335]` | 1,1267 `[0,9209–1,5332]` |
| | LightGBM | 0,9760 `[0,9592–0,9895]` | 0,0431 `[0,0312–0,0565]` | −0,8175 `[−1,2899; −0,3272]` | 0,9175 `[0,7693–1,2385]` |
| | **XGBoost** | 0,9748 `[0,9578–0,9889]` | **0,0368** `[0,0261–0,0488]` | **−0,0804** `[−0,4724; +0,2997]` | **1,1094** `[0,9329–1,4803]` |
| | Voting Ensemble | 0,9748 `[0,9579–0,9887]` | 0,0401 `[0,0290–0,0525]` | −0,4523 `[−0,8005; −0,0999]` | 1,1621 `[0,9784–1,5468]` |
| **2. Nhị phân chuyên biệt: AD vs. MCI ($n=294$)** | Logistic Regression | **0,9524** `[0,9224–0,9763]` | 0,0888 `[0,0673–0,1116]` | −1,1439 `[−1,5550; −0,7147]` | 0,9712 `[0,7809–1,3531]` |
| | Random Forest | 0,9418 `[0,9076–0,9721]` | 0,0806 `[0,0611–0,1019]` | −0,5958 `[−0,9432; −0,2459]` | 1,1278 `[0,8974–1,5473]` |
| | LightGBM | 0,9516 `[0,9174–0,9794]` | 0,0754 `[0,0542–0,0984]` | −0,8051 `[−1,2821; −0,3019]` | 0,8918 `[0,7229–1,2321]` |
| | **XGBoost** | 0,9485 `[0,9127–0,9773]` | **0,0651** `[0,0462–0,0851]` | **−0,1033** `[−0,5023; +0,3073]` | **1,0798** `[0,8732–1,4672]` |
| | Voting Ensemble | 0,9475 `[0,9124–0,9770]` | 0,0712 `[0,0521–0,0917]` | −0,4821 `[−0,8431; −0,1201]` | 1,1362 `[0,9304–1,5446]` |
| **3. Sàng lọc nhị phân: MCI+AD vs. CN ($n=523$)** | Logistic Regression | 0,9372 `[0,9160–0,9560]` | 0,0994 `[0,0842–0,1163]` | −0,0123 `[−0,3004; +0,2372]` | **1,0329** `[0,8309–1,3002]` |
| | Random Forest | 0,9331 `[0,9116–0,9519]` | 0,1035 `[0,0886–0,1185]` | −0,0188 `[−0,2569; +0,1976]` | 1,2505 `[1,0451–1,5186]` |
| | LightGBM | 0,9352 `[0,9156–0,9549]` | 0,1016 `[0,0851–0,1178]` | −0,0628 `[−0,3529; +0,2113]` | **0,9770** `[0,8357–1,2022]` |
| | **XGBoost** | **0,9389** `[0,9195–0,9568]` | **0,0991** `[0,0839–0,1150]` | **−0,0070** `[−0,2654; +0,2396]` | 1,1450 `[0,9915–1,3791]` |
| | Voting Ensemble | 0,9383 `[0,9182–0,9560]` | 0,0994 `[0,0844–0,1145]` | −0,0213 `[−0,2681; +0,2126]` | 1,2212 `[1,0501–1,4692]` |

![Đường cong Hiệu chuẩn Xác suất (Reliability Diagrams)](results/plots/test_calibration_curves.png)

**Phát hiện y sinh học máy then chốt từ phân tích Calibration:**
1. **Không có hiện tượng quá khớp xác suất (Calibration Slope $\approx 1$):** Trên cả 3 bài toán, `Calibration Slope` của `Logistic Regression` ($0,97–1,03$), `LightGBM` ($0,89–0,98$) và `XGBoost` ($1,08–1,15$) đều có khoảng tin cậy 95% chứa giá trị lý tưởng $1,0$, chứng tỏ độ trải của log-odds không bị thổi phồng do quá khớp.
2. **Bóc tách tác động dịch chuyển tiên nghiệm (Prior Shift) của `class_weight='balanced'`:** Ở bài toán phát hiện lớp thiểu số `AD` (tỷ lệ thực tế $15,1\%$ trên Test), các mô hình dùng `class_weight='balanced'` (`Logistic Regression`, `LightGBM`) đẩy tiên nghiệm huấn luyện của AD lên $1/3 \approx 33,3\%$, tạo ra độ lệch **CITL âm có ý nghĩa thống kê** ($\text{CITL}_{\text{AD}} = -1,15$ với LR và $-0,82$ với LightGBM; đường cong nằm dưới đường chéo $y = x$ ở khung trên bên trái và phải). Điều này giúp tăng mạnh Độ nhạy bắt bệnh AD lên **87,34%–89,87%** tại ngưỡng mặc định, nhưng xác suất thô $\hat{P}(\text{AD})$ ước lượng cao hơn xác suất tuyệt đối thực tế. Ngược lại, `XGBoost` (huấn luyện theo tần suất lớp tự nhiên trong `StringLabelXGBClassifier`, `src/m3_models.py#L112-L139`) đạt **hiệu chuẩn tuyệt đối xuất sắc** ($\text{CITL}_{\text{AD}} = -0,0804$, 95% CI `[-0,4724; +0,2997]` chứa $0$; $\text{ECE}_{\text{AD}} = 0,0143$; đường màu tím bám sát đường chéo $y = x$).
3. **Hiệu chuẩn tự nhiên rất tốt ở ngưỡng sàng lọc `MCI+AD vs. CN`:** Do tổng tỷ lệ suy giảm nhận thức ($56,2\%$) gần cân bằng với nhóm bình thường ($43,8\%$), cả 5 mô hình đều đạt $\text{CITL} \approx 0$ (`-0,007` đến `-0,063`, mọi 95% CI đều chứa $0$) ngay cả khi chưa hậu hiệu chuẩn. **Khuyến nghị triển khai:** Nếu dùng `LightGBM` để hiển thị xác suất nguy cơ tuyệt đối $\hat{P}(\text{AD})$ cho bác sĩ, chỉ cần cộng hiệu chỉnh hệ số chặn Platt/offset $\hat{\alpha}_{\text{CITL}}$ ước lượng trên tập Validation mà không làm thay đổi thứ hạng ROC-AUC.

### B3. Tóm tắt Kết quả Tái tạo Điền khuyết ($Y_1$) và Các Nghiên cứu Bóc tách (Ablation Studies)

- **Tầng $Y_1$ — Sai số tái tạo khi che ngẫu nhiên 15% giá trị thật trên Validation (`src/m2_imputation_comparison.py`):** Điền khuyết đa biến `MICE` giảm **82,8% RMSE** trên `ADAS13` ($10,0317 \rightarrow 1,7199$), giảm **40,3% RMSE** trên `Composite_Memory` ($0,6146 \rightarrow 0,3667$) và giảm **27,2% RMSE** trên `Hippocampus_Total` ($931,27 \rightarrow 677,87\text{ mm}^3$) so với điền trung bình `Mean`.
- **Tầng $Y_2$ — Bốn thí nghiệm Ablation trên Validation ($n = 523$, `src/m3_ablation.py` & `src/m2_baseline.py`):**

| Thí nghiệm | Cấu hình đối chứng | Kết quả trên Validation | Chênh lệch & Ý nghĩa phương pháp luận |
| :--- | :--- | :--- | :--- |
| **Ablation 0 (Rò rỉ nhãn)** | Đưa `MMSCORE` + `CDRSB` vào Logistic Regression | `Macro-F1 = 0,8645`, `AUC = 0,9721` | Tăng giả tạo **+0,0777 F1 / +0,0574 AUC** so với cấu hình sạch (`0,7868 / 0,9147`) — bằng chứng thực nghiệm của *incorporation bias*. |
| **Ablation 1 (6 cách xử lý khuyết)** | `Complete Case` vs `Mean` / `KNN-5` / `MICE` / `missForest` / `Native NaN` (cố định LightGBM) | `Complete Case`: `F1 = 0,7993` nhưng **chỉ còn 1.190 Train / 259 Val**; `MICE`: `F1 = 0,7832, AUC = 0,9216`; `missForest`: `F1 = 0,7627, AUC = 0,9179`; `Native NaN`: `AUC = 0,9225` | `Complete Case` loại bỏ **51,2% bệnh nhân** nên không được phép so sánh trực tiếp và bị loại bỏ. Các phương pháp bảo toàn 100% mẫu chênh nhau $\le 0,02$ F1 (nhỏ hơn độ rộng 95% CI $\pm 0,036$). |
| **Ablation 2 (Đa phương thức)** | `Demo (5)` $\rightarrow$ `+Cognitive (12)` $\rightarrow$ `+APOE (13)` $\rightarrow$ `+MRI (17)` | `AUC`: `0,6243` $\rightarrow$ `0,9168` $\rightarrow$ `0,9185` $\rightarrow$ `0,9224` (`Macro-F1`: `0,4578` $\rightarrow$ `0,7627`) | Khối nhận thức đóng góp bước nhảy lớn nhất (`+0,2925 AUC`); `APOE4` và `MRI` tinh chỉnh ranh giới phân lớp `MCI/AD`. |
| **Ablation 3 (Cờ giao thức)** | Không có vs Có 2 biến `_missing_indicator` | `AUC`: `0,9179` $\rightarrow$ `0,9188` (`Macro-F1`: `0,7627` $\rightarrow$ `0,7618`) | Chênh lệch nằm trong vùng nhiễu ($\Delta < 0,001$) vì `Composite_Language/Visuospatial` chỉ khuyết 10/3.485 ca ($0,29\%$), được TreeSHAP xác nhận `Mean |SHAP| = 0,0` ([shap_feature_importance.csv](results/shap_feature_importance.csv)). |
| **Ablation 4 (Trọng số lớp)** | `Uniform Weights` vs `Balanced Weights` | `Sens AD`: `76,3%` $\rightarrow$ **`82,5%`** (`Prec AD`: `76,3%` $\rightarrow$ `68,0%`) | Tăng **+6,2 điểm % độ nhạy phát hiện AD**, phù hợp mục tiêu giảm bỏ sót ca bệnh (FN) trong sàng lọc. |

### B4. Đối chiếu Công bằng với Y văn

| Công trình đối chiếu | Kết quả báo cáo trong bài gốc | Kết quả của nhóm (`nhom04`, Test $n=523$) | Phân tích các yếu tố khiến phép so sánh trực tiếp cần thận trọng |
| :--- | :--- | :--- | :--- |
| **Gasmi et al., 2026** (`@gasmi2026`) | `LightGBM Acc = 0,8156`; `Ensemble Acc = 0,8213`; **`F1 lớp AD` $\le 0,21$** | `XGBoost Acc = 0,8069`, `F1 lớp AD = 0,8129`; `LightGBM Acc = 0,7992`, **`F1 lớp AD = 0,8256`**, `Sens AD = 89,87%` | Bài gốc phân loại 5 lớp với 362 cột dẫn xuất (có chứa biến tiêu chí lâm sàng) nhưng không cân bằng trọng số nên bỏ sót gần hết lớp AD; nhóm phân loại 3 lớp sạch 19 đầu vào và khắc phục triệt để lỗi bỏ sót AD. |
| **Aracri et al., 2025** (`@aracri2025`) | `MICE+LR Acc = 0,81, F1 = 0,73`; `MICE+RF Acc = 0,76, F1 = 0,70` (2 lớp MCI vs AD) | Bài toán con nhị phân `AD vs. MCI` ($n=294$): `LR AUC = 0,9524`; `XGBoost AUC = 0,9485, Brier = 0,0651`; 3 lớp `Macro-F1 = 0,78–0,81` | Bài gốc chỉ xét 2 lớp trên tập Test nhỏ đã lọc bỏ mọi ca khuyết và vẫn giữ `MMSE`/`CDRSB`; nhóm đánh giá trên toàn bộ 523 ca Test có khuyết tự nhiên (42,3% khuyết MRI) và đã loại bỏ `MMSE`/`CDRSB`. |
| **McCombe et al., 2022** (`@mccombe2022`) | `Iterative Imputation + RF/GBDT`: `ROC-AUC = 0,885–0,896` (3 lớp, loại `MMSE`) | `ROC-AUC OvR = 0,9248–0,9352` (95% CI `[0,9059–0,9511]`) | Cùng bài toán 3 lớp loại `MMSE`; nhóm bổ sung thêm 4 dấu ấn MRI ComBat và `APOE4_Count` trên cỡ mẫu lớn hơn ($3.485$ vs $1.185$) nên AUC cao hơn. |
| **Nguyen et al., 2020** (`@nguyen2020`) | `minimalRNN + Model-fill`: `mAUC = 0,931` (dữ liệu dọc nhiều lần khám) | `XGBoost ROC-AUC OvR = 0,9352`; `LightGBM = 0,9307` ngay tại lần khám đầu tiên ($T_0$) | Bài gốc dự báo tiến triển tương lai từ chuỗi khám dọc, trong khi mô hình của nhóm là phân loại cắt ngang tại thời điểm cơ sở $T_0$. |

### B5. Timeline Thực hiện & Giải trình Các Rủi ro Kỹ thuật

| Hạng mục công việc | Phụ trách (MSSV) | Mốc | Ngày hoàn thành | Trạng thái & Minh chứng trong repo |
| :--- | :---: | :---: | :---: | :--- |
| Tích hợp dữ liệu ADNI (`ADNIMERGE2`) & Phân tích EDA 3 tầng khuyết | `20233800` | Mốc 1 | 2026-11-09 | **Xong** — Báo cáo EDA & `REPORT.pdf` Mục II.A |
| Kiểm toán đặc trưng, chia tập theo `RID` + `assert`, Baseline LR/RF | `20233800` | Mốc 2 | 2026-11-16 | **Xong** — `src/m2_feature_selection.py`, `src/m2_split.py`, `src/m2_baseline.py` |
| Pipeline `missForest`/`MICE` + 5 mô hình + 4 nghiên cứu Ablation | `20233800`, `20233740` | Mốc 3 | 2026-11-23 | **Xong** — `src/m3_models.py`, `src/m3_ablation.py`, `src/m3_tracking.py` |
| Mở khóa Test ($n=523$), 1.000× Bootstrap CI & giải thích TreeSHAP | `20233740` | Mốc 4 | 2026-11-30 | **Xong** — `src/m4_evaluation.py`, `report/results/` |
| Xác minh toàn bộ DOI qua Crossref, khóa `requirements.txt`, bổ sung Calibration (Curve, CITL, Slope + 95% CI), Datasheet & TRIPOD+AI 27 mục | `20233740`, `20233800` | Chung kết (`m4`) | 2026-12-13 | **Xong** — `submission.json`, `requirements.txt`, `report/references.bib`, `report/kiem_tra_lan_2.md`, `report/results/test_calibration_ci_1000.csv` |

---

## C. Tự Thẩm định Dự án theo Khung FAIR, Datasheet, TRIPOD+AI và PROBAST+AI

### C1. Nguyên tắc Quản trị Dữ liệu FAIR (`@wilkinson2016fair`, `@jacobsen2020fair`)

| Thành phần FAIR | Thực trạng triển khai trong dự án | Minh chứng xác thực |
| :--- | :--- | :--- |
| **Findable (Dễ tìm thấy)** | Dữ liệu trích xuất từ gói R chính thức **`ADNIMERGE2`** (phiên bản phát hành ngày `27/09/2026` trên cổng LONI IDA `https://adni.loni.usc.edu`, tài liệu phương pháp `ADNIMERGE2_R_Package_Methods_20260105.pdf`, từ điển biến `ADSP_PHC_MERGED_DATADIC_20260521` cập nhật `2026-05-21 11:36:50`). File bảng phân tích tổng hợp `adni_baseline_cn_mci_ad.csv` ($3.485 \times 33$, $744.863\text{ bytes}$) được khóa mã băm toàn vẹn **SHA-256**: `a6572e75edd8d738c0ac08d204cb7457ec6a7cad9956ffcbd4e262e5638cd501`. | Từ điển biến ADNI & checksum SHA-256 kiểm chứng bằng `hashlib.sha256` |
| **Accessible (Truy cập có kiểm soát)** | Tuân thủ nghiêm ngặt **ADNI Data Use Agreement (DUA)** và quy định quyền riêng tư của môn học (`CONTRIBUTING.md` §3.1): **tuyệt đối không đẩy dữ liệu bệnh nhân thô hay file CSV đã ghép lên kho GitHub công khai**. Repo chỉ công khai mã nguồn tiền xử lý, cấu hình kiểm toán cột và các bảng chỉ số/đồ thị tổng hợp ở cấp quần thể. | `.gitignore` & kiểm tra bằng `scripts/validate_submission.py` |
| **Interoperable (Liên thông)** | Ghép nối nhất quán theo khóa định danh chủ thể `RID` tại lượt khám cơ sở (`PHC_Visit == 1`) từ 8 bảng chuẩn hóa của `ADNIMERGE2`: `ADSP_PHC_DEMODX`, `APOERES`, `MMSE`, `CDR`, `ADAS`, `FAQ`, `ADSP_PHC_COGN`, `ADSP_PHC_T1_FS` (cùng 2 bảng `MOCA`, `NEUROBAT` ở bước phân tích EDA thô 10 bảng). Các thể tích MRI đã đồng hiệu chỉnh liên máy chụp bằng thuật toán **ComBat** và chuẩn hóa theo thể tích nội sọ (`eTIV`). | Bảng từ điển đặc trưng tại Mục C2 dưới đây |
| **Reusable (Tái sử dụng)** | Cố định toàn bộ hạt giống ngẫu nhiên (`SEED = 42`), khóa cứng phiên bản 10 thư viện cốt lõi trong [requirements.txt](../requirements.txt) (Python `3.11.9`), tách biệt rõ các mô-đun theo từng mốc `m2` $\rightarrow$ `m3` $\rightarrow$ `m4` và xuất toàn bộ bảng kết quả kiểm chứng ra CSV trong `report/results/`. | [requirements.txt](../requirements.txt), [README.md](../README.md), `src/` |

### C2. Datasheet cho Bộ dữ liệu Phân tích (`adni_baseline_cn_mci_ad.csv` — theo khung `@gebru2021datasheets`)

1. **Động cơ (Motivation):** Bộ dữ liệu được xây dựng nhằm nghiên cứu ảnh hưởng của các cơ chế khuyết dữ liệu thực tế (khuyết theo giao thức nghiên cứu, khuyết cụm lâm sàng/hình ảnh) và các thuật toán điền khuyết đa biến lên bài toán sàng lọc, phân loại 3 giai đoạn `CN / MCI / AD` mà không mắc lỗi rò rỉ dữ liệu hay ô nhiễm tiêu chí gán nhãn.
2. **Thành phần (Composition):**
   - **Đơn vị bản ghi:** Mỗi dòng đại diện cho đúng **1 bệnh nhân duy nhất (`RID`) tại lần khám cơ sở (*baseline visit*, $T_0$)**. Tổng số bản ghi $=$ tổng số bệnh nhân $= \mathbf{3.485}$ (mất cân bằng cấp mẫu và cấp bệnh nhân trùng khít nhau: `CN` $1.523$ [43,70%], `MCI` $1.432$ [41,09%], `AD` $530$ [15,21%]; $IR = 2,87:1$; Shannon Entropy $H(Y) = 1,462 / 1,585\text{ bits}$).
   - **Phân bố nhân khẩu học & chủng tộc (`ADSP_PHC_DEMODX`):** Giới tính: Nữ $1.801$ ($51,68\%$), Nam $1.684$ ($48,32\%$). Dân tộc (`Ethnicity`): Không phải gốc Tây Ban Nha/Mỹ Latinh (`2`) $3.230$ ($92,68\%$), Gốc Tây Ban Nha/Mỹ Latinh (`1`) $238$ ($6,83\%$), Khuyết $17$ ($0,49\%$). Chủng tộc (`Race`, mã NIH `PHC_Race`): Da trắng (`5`) $2.828$ ($81,15\%$), Da đen/Mỹ gốc Phi (`3`) $420$ ($12,05\%$), Châu Á (`2`) $124$ ($3,56\%$), Đa chủng tộc/Khác (`6`) $102$ ($2,93\%$), Thổ dân châu Mỹ/Alaska (`1`) $8$ ($0,23\%$), Hawaii/Thái Bình Dương (`4`) $3$ ($0,09\%$).
3. **Quy trình thu thập & Tiền xử lý tổng hợp (Collection & Preprocessing):**
   - Trích xuất các ca có `PHC_Visit == 1` và `PHC_Diagnosis` $\in \{1\text{ (CN)}, 2\text{ (MCI)}, 3\text{ (AD)}\}$ (loại mã `4` sa sút trí tuệ không phải AD và `5` chẩn đoán khác).
   - Các mã thiếu đặc thù của ADNI (`-1`, `-4`) được chuyển thành `NaN` trước mọi bước thống kê. Các chỉ số MRI hai bán cầu được tổng hợp thành tổng thể tích hoặc trung bình độ dày vỏ não để giảm đa cộng tuyến.
4. **Từ điển 17 đặc trưng dự báo tại $T_0$ + 2 cờ giao thức + nhãn kết cục ($N = 3.485$):**

| Nhóm | Tên biến trong mô hình | Nguồn bảng gốc | Đơn vị / Mã hóa | Tỷ lệ khuyết ($n$, %) | Phân phối toàn tập ($\text{Mean} \pm \text{SD}$ `[Min – Max]`) |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Nhãn ($Y$)** | `Diagnosis` | `ADSP_PHC_DEMODX` | `CN`, `MCI`, `AD` | 0 (0,00%) | CN: 1.523 · MCI: 1.432 · AD: 530 |
| **Nhân khẩu** | `Age` | `ADSP_PHC_DEMODX` | Năm tuổi | 0 (0,00%) | $72,02 \pm 7,67$ `[50,45 – 91,45]` |
| | `Sex` | `ADSP_PHC_DEMODX` | `1`=Nam, `2`=Nữ | 0 (0,00%) | Nam 48,32% · Nữ 51,68% |
| | `Education` | `ADSP_PHC_DEMODX` | Số năm đi học | 6 (0,17%) | $16,11 \pm 2,70$ `[4,00 – 20,00]` |
| | `Ethnicity` | `ADSP_PHC_DEMODX` | `1`=Hispanic, `2`=Non-Hispanic | 17 (0,49%) | Mã `2`: 92,68% · Mã `1`: 6,83% |
| | `Race` | `ADSP_PHC_DEMODX` | Mã NIH `1..6` | 0 (0,00%) | Da trắng (`5`): 81,15% · Da đen (`3`): 12,05% |
| **Nhận thức** | `ADAS13` | `ADAS` (`TOTAL13`) | Điểm (0–85, cao = nặng) | 674 (19,34%) | $15,38 \pm 9,53$ `[0,00 – 56,00]` |
| | `ADAS11` | `ADAS` (`TOTSCORE`) | Điểm (0–70, cao = nặng) | 674 (19,34%) | $9,75 \pm 6,48$ `[0,00 – 42,67]` |
| | `FAQTOTAL` | `FAQ` | Điểm sinh hoạt (0–30) | 684 (19,63%) | $3,55 \pm 5,86$ `[0,00 – 30,00]` |
| | `Composite_Memory` | `ADSP_PHC_COGN` (`PHC_MEM`) | Z-score đồng hiệu chỉnh | 8 (0,23%) | $+0,22 \pm 0,70$ `[−2,47 – +2,59]` |
| | `Composite_Executive` | `ADSP_PHC_COGN` (`PHC_EXF`) | Z-score đồng hiệu chỉnh | 17 (0,49%) | $+0,19 \pm 0,42$ `[−1,39 – +1,80]` |
| | `Composite_Language` | `ADSP_PHC_COGN` (`PHC_LAN`) | Z-score đồng hiệu chỉnh | 10 (0,29%) | $+0,25 \pm 0,41$ `[−2,26 – +2,18]` |
| | `Composite_Visuospatial` | `ADSP_PHC_COGN` (`PHC_VSP`) | Z-score đồng hiệu chỉnh | 10 (0,29%) | $+0,18 \pm 0,35$ `[−1,42 – +0,69]` |
| **Cờ khuyết** | `Composite_Language_missing_indicator` | Sinh từ `Composite_Language` | Nhị phân `{0, 1}` | 0 (0,00%) | Giá trị `1`: 10 ca (0,29%) |
| | `Composite_Visuospatial_missing_indicator` | Sinh từ `Composite_Visuospatial` | Nhị phân `{0, 1}` | 0 (0,00%) | Giá trị `1`: 10 ca (0,29%) |
| **MRI ComBat** | `Hippocampus_Total` | `ADSP_PHC_T1_FS` | $\text{mm}^3$ (Trái + Phải) | 1.473 (42,27%) | $7.158,5 \pm 1.032,3$ `[3.358,1 – 10.951,3]` |
| | `Ventricles_Total` | `ADSP_PHC_T1_FS` | $\text{mm}^3$ (Não thất bên T+P) | 1.473 (42,27%) | $35.138,6 \pm 20.629,5$ `[3.229,0 – 135.657,8]` |
| | `Entorhinal_Thickness_Avg` | `ADSP_PHC_T1_FS` | $\text{mm}$ (Trung bình T & P) | 1.473 (42,27%) | $3,26 \pm 0,43$ `[1,40 – 4,35]` |
| | `BrainSegVol_to_eTIV_combat` | `ADSP_PHC_T1_FS` | Tỷ số không thứ nguyên | 1.473 (42,27%) | $0,715 \pm 0,038$ `[0,478 – 1,043]` |
| **Di truyền** | `APOE4_Count` | `APOERES` (`GENOTYPE`) | Số bản sao alen $\varepsilon 4 \in \{0,1,2\}$ | 761 (21,84%) | $0,55 \pm 0,66$ `[0 – 2]` |

5. **Mục đích khuyến nghị & Giới hạn (Uses & Limitations):** Chỉ dùng cho nghiên cứu học máy y sinh học đã ký DUA với ADNI; **không dùng làm thiết bị chẩn đoán lâm sàng độc lập** khi chưa ngoại kiểm trên quần thể bệnh viện địa phương (do đoàn hệ ADNI tại Bắc Mỹ có trình độ học vấn rất cao $16,11 \pm 2,70$ năm và người da trắng chiếm $81,15\%$). Không chứa bất kỳ thông tin định danh trực tiếp nào (`RID` là mã số giả danh của ADNI).

### C3. Lựa chọn Guideline Báo cáo (§3.2) và Định nghĩa Kết cục / Thời điểm Dự đoán $T_0$

- **Guideline báo cáo được chọn:** **TRIPOD+AI (`@collins2024tripodai`)**, vì mục tiêu trung tâm của dự án là **phát triển và đánh giá nội bộ mô hình dự đoán chẩn đoán đa biến có sử dụng học máy** (5 bộ phân loại kết hợp đường ống điền khuyết đa biến). *STARD-AI* không phù hợp bằng vì dành cho nghiên cứu kiểm định độ chính xác chẩn đoán của một xét nghiệm/thiết bị đã khóa cố định; *DECIDE-AI* dành cho thử nghiệm triển khai lâm sàng giai đoạn sớm có tương tác người–máy trực tiếp. Với tầng thực nghiệm che khuyết 15% ($Y_1$), nhóm kết hợp cấu trúc mô phỏng thống kê (mục tiêu, cơ chế tạo khuyết, đối tượng ước lượng, phương pháp, độ đo RMSE/MAE).
- **Định nghĩa Kết cục (Outcome / Label):** Nhãn chẩn đoán lâm sàng 3 lớp `CN` (*Cognitively Normal*), `MCI` (*Mild Cognitive Impairment*), `AD` (*Alzheimer's Dementia*) lấy từ trường `PHC_Diagnosis` của bảng đồng hiệu chỉnh `ADSP_PHC_DEMODX` tại lần khám cơ sở.
- **Thời điểm dự đoán $T_0$ và tính sẵn có của biến tại $T_0$:**
  - **$T_0$:** Thời điểm hoàn tất đợt đánh giá cơ sở (*Baseline Visit*, `PHC_Visit == 1`) khi bệnh nhân đến khám sàng lọc trí nhớ lần đầu. Đây là bài toán **dự đoán chẩn đoán cắt ngang (*diagnostic prediction model*) tại $T_0$**, tuyệt đối không dùng bất kỳ thông tin hay lượt khám nào sau $T_0$ để điền khuyết hoặc huấn luyện.
  - **Các biến có sẵn tại $T_0$:** 17 biến độc lập (nhân khẩu học, các bài test tâm thần kinh thành phần/tổng hợp, MRI sọ não cấu trúc T1-weighted chụp tại baseline, kiểu gen máu tĩnh mạch `APOE4`) + 2 cờ trạng thái khuyết tại $T_0$.
  - **Các biến bị loại trừ chủ động tại $T_0$ để chặn suy luận vòng quanh:** `MMSCORE`, `CDGLOBAL`, `CDRSB`, `LIMMTOTAL`, `LDELTOTAL` (và biến thời gian hành chính `Diagnosis_Date`).

### C4. Tự Thẩm định Dự án của Nhóm bằng PROBAST+AI (`@moons2025probastai`)

| Miền PROBAST+AI | Mức nguy cơ sai lệch (RoB) | Căn cứ xác thực trong mã nguồn repo (`file:dòng`) | Biện pháp giảm thiểu đã làm & Hướng khắc phục tiếp |
| :--- | :---: | :--- | :--- |
| **1. Người tham gia & Nguồn dữ liệu** | **Trung bình / Không rõ** | Bảo toàn toàn bộ $N = 3.485$ bệnh nhân baseline qua 5 pha ADNI1/GO/2/3/4, không lọc bỏ ca khuyết trên tập Test (`src/m2_feature_selection.py#L122-L139`, `src/m2_split.py#L28-L70`). Tuy nhiên, đây là đoàn hệ tình nguyện nghiên cứu tại Bắc Mỹ (81,15% da trắng, học vấn trung bình 16,1 năm) và tỷ lệ MCI/AD biến thiên theo từng pha tuyển chọn. | Đã giữ 100% ca khuyết tự nhiên trong Test ($n = 523$); báo cáo đầy đủ phân bố chủng tộc/học vấn trong Datasheet (Mục C2); ghi nhận rõ yêu cầu ngoại kiểm trên đoàn hệ độc lập (OASIS-3 / AIBL / bệnh viện Việt Nam) trước khi ứng dụng lâm sàng. |
| **2. Biến dự báo (Predictors)** | **Thấp đến Trung bình** | Đã kiểm toán toàn bộ 33 cột và loại bỏ `MMSCORE`, `CDGLOBAL`, `CDRSB` cùng các cột dư thừa (`src/m2_feature_selection.py#L15-L90`). Mọi biến dự báo đều đo tại $T_0$, không dùng dữ liệu tương lai. Điểm cần lưu ý: MRI khuyết 42,27% và biến phân loại `Race`/`Ethnicity` hiện mã hóa bằng `OrdinalEncoder` (`src/m3_models.py#L93-L96`). | Đã đối chứng 6 chiến lược điền khuyết (Ablation 1) và kiểm tra đóng góp từng khối biến (Ablation 2); TreeSHAP xác nhận `Sex`/`Ethnicity` và 2 cờ giao thức có tác động gần bằng 0 ([shap_feature_importance.csv](results/shap_feature_importance.csv)). Vòng tới có thể thay `OrdinalEncoder` bằng `OneHotEncoder` cho biến danh định. |
| **3. Kết cục (Outcome & Incorporation Bias)** | **Trung bình** *(đã giảm mạnh so với y văn)* | Nhãn lấy từ `PHC_Diagnosis` chuẩn hóa. Đã loại bỏ 5 thang điểm tiêu chí gán nhãn trực tiếp và chứng minh bằng thực nghiệm việc loại bỏ này chặn được mức tăng AUC ảo $+0,0574$ (`src/m2_baseline.py#L50-L62`, `#L164-L217`). Dù vậy, `Composite_Memory`, `FAQTOTAL` và `ADAS13` vẫn phản ánh cùng miền triệu chứng lâm sàng mà hội đồng chẩn đoán tham khảo. | Đã công khai minh bạch rủi ro tương quan triệu chứng–nhãn trong mục Thảo luận/Hạn chế và tách riêng đánh giá đóng góp của khối MRI + `APOE4` khách quan. |
| **4. Phân tích (Analysis)** | **Thấp** | (i) Chia phân tầng theo `RID` kèm kiểm tra `assert_no_rid_overlap` (`src/m2_split.py#L73-L82`); (ii) Đóng gói `ColumnTransformer` + `Classifier` trong `Pipeline` chỉ `fit` trên Train (`src/m3_models.py#L80-L106`, `#L200-L215`); (iii) Tập Test khóa kín $n = 523$ (79 ca AD, 215 MCI, 229 CN); (iv) Đã tính đủ **ROC-AUC, PR-AUC, Brier, CITL, Calibration Slope, Reliability Diagrams kèm 1.000× Bootstrap 95% CI** (`src/m4_evaluation.py#L59-L337`). Hạn chế nhỏ còn lại: đánh giá trên 1 phép chia hold-out 70/15/15 cố định thay vì nested CV nhiều lần lặp, và cỡ mẫu lớp AD trên Test ($n = 79$) làm độ rộng 95% CI của Độ nhạy AD khoảng $\pm 6,5\%$. | Đã báo cáo đầy đủ khoảng tin cậy 95% cho toàn bộ 50 chỉ số/mô hình trong [test_bootstrap_ci_1000.csv](results/test_bootstrap_ci_1000.csv) và chốt vai trò mô hình dựa trên Validation thay vì chọn hậu kiểm trên Test. |

- **Đánh giá tính áp dụng tổng thể (Applicability):** **Trung bình – Cao cho phòng khám chuyên khoa trí nhớ có chụp MRI sọ não**, **Thấp cho sàng lọc cộng đồng tuyến xã/phường** (nơi chưa có MRI FreeSurfer hay xét nghiệm gen `APOE4` — ở tuyến cơ sở cần rút gọn về cấu hình `Demographics + Cognitive` 12 biến đạt `Val AUC = 0,9168` ở Ablation 2).

### C5. Bảng Kiểm Nhanh theo Phụ lục §7

| Hạng mục kiểm tra bắt buộc | Trạng thái | Bằng chứng xác thực trong PR |
| :--- | :---: | :--- |
| 1. Datasheet đầy đủ cho bảng phân tích | **Đạt** | Mục C2 file này (đủ động cơ, thành phần, phân bố chủng tộc/giới/tuổi, từ điển 19 biến + đơn vị + tỷ lệ khuyết) |
| 2. Phiên bản dữ liệu + mã băm SHA-256 | **Đạt** | Mục C1 (`ADNIMERGE2` bản `27Sep2026`, SHA-256: `a6572e75...5638cd501`) |
| 3. Không chứa định danh bệnh nhân; tuân thủ DUA | **Đạt** | Chỉ dùng MSSV thành viên; không commit dữ liệu bệnh nhân ADNI; `RID` là mã giả danh |
| 4. Chọn đúng guideline theo câu hỏi nghiên cứu + điền đủ checklist | **Đạt** | Chọn **TRIPOD+AI** (Mục C3) + điền đủ **27 mục chính** tại Mục C6 dưới đây |
| 5. Định nghĩa rõ Outcome, nhãn, thời điểm $T_0$ và biến tại $T_0$ | **Đạt** | Mục C3 & bảng từ điển Mục C2 (`PHC_Visit == 1`, loại 5 biến tiêu chí gán nhãn) |
| 6. Chia theo bệnh nhân (`RID`); mọi bước tiền xử lý chỉ `fit` trên Train | **Đạt** | `src/m2_split.py#L73-L82` (`assert_no_rid_overlap` PASSED) & `src/m3_models.py#L200-L215` |
| 7. Có mô hình mốc Logistic Regression | **Đạt** | Bảng B1a, B1b, B2 (`Logistic Regression` đạt `Test AUC = 0,9290`, `Sens AD = 87,34%`) |
| 8. Báo cáo AUC + Calibration (curve, CITL, slope) + Brier kèm 95% CI | **Đạt** | Bảng B1b, B2, hình [test_calibration_curves.png](results/plots/test_calibration_curves.png) & file [test_calibration_ci_1000.csv](results/test_calibration_ci_1000.csv) |
| 9. Biện luận cỡ mẫu và giới hạn về tính áp dụng / ngoại kiểm | **Đạt** | Mục C4 & Mục 9 trong Checklist TRIPOD+AI dưới đây |

### C6. Checklist TRIPOD+AI 27 Mục Đã Điền Đầy Đủ (Collins et al., 2024 — BMJ `10.1136/bmj-2023-078378`)

*(Ký hiệu phạm vi: `D` = Phát triển mô hình, `E` = Đánh giá mô hình, `D;E` = Áp dụng cho cả hai).*

| Mục | Phần / Chủ đề TRIPOD+AI (27 mục chính) | Phạm vi | Trạng thái | Vị trí & Nội dung đáp ứng cụ thể trong Hồ sơ nộp bài |
| :---: | :--- | :---: | :---: | :--- |
| **1** | **Tiêu đề (Title):** Xác định rõ nghiên cứu phát triển/đánh giá mô hình dự đoán đa biến dùng AI/ML, quần thể đích và kết cục. | D;E | **Đạt** | Tiêu đề trong `REPORT.pdf` (trang 1) & `README.md`: nêu rõ xử lý dữ liệu khuyết đa phương thức và phân loại `CN / MCI / AD` trên đoàn hệ ADNI bằng học máy. |
| **2** | **Tóm tắt (Abstract):** Tóm tắt có cấu trúc (bối cảnh, nguồn dữ liệu, cỡ mẫu, biến dự báo, phương pháp ML, hiệu năng kèm CI, kết luận). | D;E | **Đạt** | Phần *Abstract* của `REPORT.pdf` (trang 1) & phần mở đầu `README.md` + Bảng B1b/B2 của file này. |
| **3** | **Giới thiệu — Bối cảnh (Background `3a–3c`):** Nêu bối cảnh lâm sàng, vị trí trong quy trình chăm sóc, người dùng dự kiến, tổng quan mô hình trước đó và bất bình đẳng y tế liên quan. | D;E | **Đạt** | `REPORT.pdf` Mục I.A–I.B (phân tích chi phí bất đối xứng FN vs FP ở tuyến sàng lọc trí nhớ, ma trận 10 bài) & Mục C2/C4 file này (ghi nhận chênh lệch học vấn/chủng tộc trong ADNI). |
| **4** | **Giới thiệu — Mục tiêu (Objectives):** Nêu rõ mục tiêu phát triển kết hợp đánh giá nội bộ trên tập kiểm thử độc lập. | D;E | **Đạt** | `REPORT.pdf` cuối Mục I.B & Mục C3 file này (phát triển pipeline chống rò rỉ + đối chứng 6 chiến lược điền khuyết + đánh giá trên Test khóa kín $n=523$). |
| **5** | **Phương pháp — Nguồn dữ liệu (`5a–5b`):** Mô tả nguồn dữ liệu, tính đại diện và khung thời gian thu nhận các pha nghiên cứu. | D;E | **Đạt** | `REPORT.pdf` Mục II.A & Mục C1–C2 file này: gói `ADNIMERGE2` (`27Sep2026`) bao phủ 5 giai đoạn `ADNI1` (2004–2009), `ADNIGO` (2009–2011), `ADNI2` (2011–2016), `ADNI3` & `ADNI4` (2016–2026). |
| **6** | **Phương pháp — Người tham gia (`6a–6b`):** Bối cảnh cơ sở thu thập và tiêu chí chọn/loại người tham gia. | D;E | **Đạt** | Mục C2 file này: các trung tâm lâm sàng ADNI Bắc Mỹ; chọn mọi chủ thể có lần khám cơ sở `PHC_Visit == 1` và nhãn `PHC_Diagnosis` $\in \{1, 2, 3\}$ ($N = 3.485$). |
| **7** | **Phương pháp — Biến dự báo & Tiền xử lý (`7a–7b`):** Định nghĩa tất cả biến dự báo tại $T_0$ và quy trình trích xuất/hiệu chỉnh đặc trưng. | D;E | **Đạt** | `REPORT.pdf` Mục II.B, `src/m2_feature_selection.py#L15-L90` & Bảng từ điển Mục C2 file này (17 biến tại $T_0$ gồm Z-score ADSP-PHC, MRI hiệu chỉnh ComBat chia `eTIV`, `APOE4_Count` + 2 cờ giao thức). |
| **8** | **Phương pháp — Kết cục (Outcome):** Định nghĩa rõ kết cục, cách đo, thời điểm đánh giá và kiểm soát lồng ghép biến dự báo–nhãn. | D;E | **Đạt** | Mục C3 file này & `src/m2_feature_selection.py#L50-L52`: nhãn `CN/MCI/AD` tại baseline; loại bỏ 5 biến tiêu chí gán nhãn trực tiếp (`MMSCORE`, `CDRSB`, `CDGLOBAL`, `LIMMTOTAL`, `LDELTOTAL`). |
| **9** | **Phương pháp — Cỡ mẫu (Sample size):** Giải thích cách xác định cỡ mẫu và đánh giá mức độ đủ mẫu (`@riley2020samplesize`). | D | **Đạt** | Sử dụng tối đa toàn bộ $N = 3.485$ bệnh nhân hợp lệ của `ADNIMERGE2`. Tập Train có $2.439$ ca ($371$ ca ở lớp nhỏ nhất AD) cho $19$ đầu vào $\Rightarrow$ tỷ lệ **EPV $\approx 371 / 19 = 19,5$ sự kiện/biến** (vượt ngưỡng tối thiểu $\ge 10$–$15$ EPV cho hồi quy/phân loại đa biến). Tập Test có $n = 523$ ($79$ ca AD), đủ ước lượng AUC với bán kính 95% CI $\approx \pm 0,017$, nhưng độ nhạy riêng lớp AD có CI rộng hơn ($\pm 6,5\%$) — đã báo cáo tường minh. |
| **10** | **Phương pháp — Dữ liệu khuyết (`10a–10b`):** Mô tả cơ chế khuyết, quy trình điền khuyết khi huấn luyện và cách xử lý ca khuyết khi vận hành thực tế. | D | **Đạt** | `REPORT.pdf` Mục II.A–II.B & `src/m3_models.py#L46-L106`: phân tích 3 tầng khuyết (MCAR/MAR/nghi ngờ MNAR); `IterativeImputer` (`missForest`/`MICE`) chỉ `fit` trên Train; khi triển khai thực tế, bệnh nhân thiếu MRI/APOE được điền tự động qua đối tượng `Pipeline.transform()` đã đóng gói sẵn. |
| **11** | **Phương pháp — Phân tích thống kê & Học máy (`11a–11c`):** Cách chia tập, kiến trúc 5 mô hình, kiểm soát quá khớp và phương pháp đánh giá. | D;E | **Đạt** | `src/m2_split.py` (chia theo `RID` 70/15/15, `seed=42`), `src/m3_models.py` (kiểm soát `max_depth=4..10`, điều chuẩn $\ell_2$, cân bằng trọng số lớp), `src/m4_evaluation.py` (1.000× Bootstrap 95% CI, Calibration, TreeSHAP). |
| **12** | **Phương pháp — Thiết kế đánh giá mô hình (`12a–12g`):** Tập đánh giá, đối sánh baseline, ngưỡng/cờ rủi ro, phân nhóm, độ đo tổng thể, hiệu chỉnh và dạng đóng gói mô hình. | E | **Đạt một phần** | Đã có tập Test khóa kín ($12a$), đối sánh baseline Logistic Regression & 6 imputers ($12b$), cờ cảnh báo lâm sàng *Clinical Flag* cho ca ranh giới xác suất suýt soát ($12c$), đủ bộ metric phân biệt + hiệu chuẩn ($12e$), phân tích nhu cầu hiệu chỉnh offset CITL ($12f$) và pipeline Python chạy lại được ($12g$). Riêng kiểm toán hiệu năng định lượng theo từng phân nhóm chủng tộc/giới tính ($12d$) được ghi nhận là bước mở rộng ở vòng tiếp theo. |
| **13** | **Khoa học mở — Đạo đức & Cấp phép (Ethical approval):** Nguồn phê duyệt đạo đức và đồng thuận người tham gia. | D;E | **Đạt** | Nghiên cứu thứ cấp trên dữ liệu ADNI đã được Hội đồng Đạo đức (IRB) tại tất cả các điểm lâm sàng Hoa Kỳ/Canada phê duyệt và có văn bản đồng thuận của người tham gia; nhóm truy cập theo thỏa thuận ADNI DUA (Mục C1). |
| **14** | **Khoa học mở — Đăng ký nghiên cứu (Registration):** Thông tin đăng ký đề cương tiền nghiệm nếu có. | D;E | **Đạt (Nêu rõ)** | Không đăng ký trên PROSPERO/OSF vì đây là đồ án nghiên cứu học phần đại học (`ET4248`); quy trình khóa tập Test được kiểm soát qua lịch sử Git theo các mốc M1–M4. |
| **15** | **Khoa học mở — Xung đột lợi ích (Competing interests):** Khai báo tài trợ và xung đột lợi ích. | D;E | **Đạt** | Nhóm tác giả cam kết không có bất kỳ xung đột lợi ích tài chính hay cá nhân nào; nghiên cứu không nhận tài trợ thương mại. |
| **16** | **Khoa học mở — Chia sẻ dữ liệu & Mã nguồn (Data/Code availability):** Quyền truy cập dữ liệu và link mã nguồn. | D;E | **Đạt** | Toàn bộ mã nguồn, `requirements.txt`, `references.bib` và CSV/PNG kết quả công khai trong thư mục `submissions/sa_sut_tri_tue_n04/`; dữ liệu gốc ADNI truy cập qua đăng ký DUA tại `https://adni.loni.usc.edu`. |
| **17** | **Khoa học mở — Truy cập mô hình (Model access):** Cách truy cập và chạy lại mô hình đã huấn luyện. | D;E | **Đạt** | Tái tạo 100% pipeline mô hình qua lệnh `python src/m4_evaluation.py` với `SEED = 42` và phiên bản thư viện khóa trong `requirements.txt`. |
| **18** | **Sự tham gia của bệnh nhân & cộng đồng (PPI):** Mô tả sự tham gia của bệnh nhân vào thiết kế nghiên cứu. | D;E | **Đạt (Nêu rõ)** | Không có sự tham gia trực tiếp của bệnh nhân/cộng đồng trong quá trình thiết kế thực nghiệm thứ cấp này. |
| **19** | **Kết quả — Luồng người tham gia, Đặc trưng cơ sở & Tỷ lệ khuyết (`19a–19c`):** Số lượng mẫu từng bước, thống kê mô tả và tần suất khuyết từng biến. | D;E | **Đạt** | `REPORT.pdf` Mục II.A (Bảng II) & Mục B1, C2 file này (luồng lọc $N=3.485 \rightarrow 2.439 / 523 / 523$, thống kê nhân khẩu học và tỷ lệ khuyết chính xác của toàn bộ 19 cột). |
| **20** | **Kết quả — Quá trình phát triển mô hình:** Số mẫu huấn luyện, siêu tham số chốt và kết quả chọn lọc/bóc tách trên Validation. | D | **Đạt** | `REPORT.pdf` Mục II.C, III.A–III.B & Bảng B1a, B3 file này ([val_metrics_comparison.csv](results/val_metrics_comparison.csv)). |
| **21** | **Kết quả — Đặc tả mô hình hoàn chỉnh (Model specification):** Cấu trúc đầy đủ của pipeline và tầm quan trọng đặc trưng. | D | **Đạt** | `src/m3_models.py#L80-L215` (cấu trúc `ColumnTransformer` + 5 bộ phân loại) kèm bảng trọng số đóng góp TreeSHAP toàn cục tại [shap_feature_importance.csv](results/shap_feature_importance.csv). |
| **22** | **Kết quả — Hiệu năng mô hình (`22a` Phân biệt, `22b` Hiệu chuẩn, `22c` Phân nhóm):** Báo cáo đầy đủ kèm 95% CI và đồ thị. | D;E | **Đạt (`22a, 22b`) / Một phần (`22c`)** | `22a`: Bảng B1b, ROC/PR curves (`test_multiclass_roc_curves.png`, `test_precision_recall_curves.png`). `22b`: Bảng B2 (Brier, CITL, Calibration Slope + 95% CI) & đồ thị `test_calibration_curves.png`. `22c`: Đã phân tích hiệu năng riêng trên từng tầng bệnh (`CN`, `MCI`, `AD`, `AD vs MCI`); phân rã theo chủng tộc/giới tính là hướng mở rộng. |
| **23** | **Kết quả — Đánh giá độc lập & Đối chiếu Val–Test:** Tổng hợp kết quả mở khóa tập Test và kiểm chứng khoảng cách tổng quát hóa. | E | **Đạt** | Bảng B1a vs B1b, biểu đồ `test_val_generalization_gap.png` và `test_confusion_matrices.png` trong `report/results/plots/`. |
| **24** | **Kết quả — Cập nhật / Tái hiệu chuẩn mô hình (Model updating):** Kết quả tái hiệu chuẩn nếu thực hiện. | E | **Đạt (Nêu rõ)** | Không can thiệp sửa trọng số sau khi mở khóa Test để giữ tính khách quan tuyệt đối của tập kiểm thử; đã định lượng chính xác độ lệch hệ số chặn $\text{CITL}_{\text{AD}}$ làm cơ sở cho bước Platt/intercept recalibration khi triển khai. |
| **25** | **Thảo luận — Diễn giải & Hạn chế (Interpretation & Limitations):** Diễn giải kết quả trong bối cảnh y văn và phân tích các nguồn sai lệch. | D;E | **Đạt** | `REPORT.pdf` Mục III.C–IV & Mục B2, B4, C4 file này (thảo luận sự chồng lấn 95% CI, đánh đổi Độ nhạy AD vs CITL, giới hạn đoàn hệ Bắc Mỹ và tương quan triệu chứng–nhãn). |
| **26** | **Thảo luận — Ý nghĩa lâm sàng & Công bằng y tế (Implications):** Tính khái quát hóa và tác động tới quy trình lâm sàng. | D;E | **Đạt** | `REPORT.pdf` Mục III.D–IV & Mục C4 file này: đóng vai trò công cụ hỗ trợ sàng lọc phân tầng nguy cơ kèm giải thích TreeSHAP cấp cá thể và *Clinical Flag* cho ca ranh giới (như `RID 1102`: $P(\text{AD})=49,34\%$ vs $P(\text{MCI})=48,58\%$). |
| **27** | **Thảo luận — Vận hành thực tế (`27a` Xử lý thiếu dữ liệu đầu vào, `27b` Yêu cầu chuyên môn người dùng, `27c` Bước tiếp theo):** Hướng dẫn triển khai an toàn. | D;E | **Đạt** | `27a`: Pipeline tự động nội suy bệnh nhân thiếu MRI/APOE qua `missForest` đã khớp trên Train. `27b`: Dành cho bác sĩ chuyên khoa thần kinh/lão khoa đọc kèm biểu đồ SHAP Waterfall, không tự động kết luận thay bác sĩ. `27c`: Mở rộng sang dữ liệu dọc, mô hình hóa MNAR, tái hiệu chuẩn xác suất và ngoại kiểm đa trung tâm. |

**Tổng kết mức độ đáp ứng TRIPOD+AI:** **25/27 mục Đạt hoàn toàn**, **2/27 mục Đạt một phần** (tiểu mục phân tích hiệu năng theo nhóm nhân khẩu học `12d`/`22c` — đã nêu rõ hạn chế và hướng bổ sung).

---

## D. Khai báo Sử dụng Trí tuệ Nhân tạo (AI Disclosure)

| Công cụ AI sử dụng | Phạm vi & Mục đích hỗ trợ | Quy trình nhóm tự kiểm chứng độc lập (Verification & Accountability) |
| :--- | :--- | :--- |
| **Claude (Anthropic) & Gemini / Antigravity (Google DeepMind)** | (1) Hỗ trợ rà soát cấu trúc mã nguồn mô-đun hóa `src/m2_*.py` – `src/m4_evaluation.py` và cài đặt hàm giải số `compute_binary_calibration` (CITL, Calibration Slope, Reliability Diagrams); (2) Hỗ trợ truy vấn tự động Crossref REST API để kiểm tra chéo DOI và xuất chuẩn BibTeX (`report/references.bib`); (3) Hỗ trợ biên tập cấu trúc bảng biểu Markdown cho báo cáo tự thẩm định FAIR / TRIPOD+AI / PROBAST+AI & Datasheet. | (1) **Kiểm chứng chống ảo giác tài liệu:** Truy vấn trực tiếp `https://api.crossref.org/works/<doi>` cho toàn bộ 22 mục trong `references.bib`, loại bỏ 2 mục sai khớp DOI ở bản nháp cũ và đối chiếu thủ công số liệu/số trang trên các file PDF gốc (`@chandrasekaran2024`, `@aracri2025`, `@haridas2024`); (2) **Kiểm chứng thực nghiệm số liệu:** Trực tiếp chạy lại toàn bộ lệnh `python src/m4_evaluation.py` trên tập `adni_baseline_cn_mci_ad.csv` (kiểm tra mã băm SHA-256 và lệnh `assert_no_rid_overlap`), đối chiếu từng con số trong Bảng B1a, B1b, B2 khớp 100% với 5 file CSV trong `report/results/`; (3) **Kiểm chứng quy chuẩn nộp bài:** Chạy `python scripts/validate_submission.py submissions/sa_sut_tri_tue_n04` đảm bảo tuân thủ tuyệt đối quy tắc bảo mật, kích thước file và schema JSON. |
