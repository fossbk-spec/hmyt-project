# Bài kiểm tra lần 3 — n17 — x_quang_metadata

- Fork: https://github.com/pthaianh2006-rgb/hmyt-project. Nhánh nộp: `gd7-ieee-paper`. Nhánh được tạo trong đợt hoàn thiện này; không ghi ngược thành nhánh đã tồn tại ở các mốc trước.
- Snapshot phân công tự khai trước khi thay đổi người phụ trách, ngày 27/12/2026: **202414821 — 60%** (code, mô hình, đánh giá, Data Steward); **202414865 — 20%** (y văn, báo cáo); **202414845 — 20%** (slides, kiểm tra đầu ra). Đây là tỷ lệ tự khai trước đó; thống kê Git được trình bày riêng. Cập nhật 28/12: đại diện thông báo hai thành viên còn lại đã rút, phần hoàn thiện hiện do 202414821 đảm nhiệm với AI hỗ trợ; xem C3. Chưa có xác nhận điều chỉnh nhóm của GV.
- SHA nộp KT2: `9ba640266d7170bc37385fa0e8da931af91dcb98`. [Comment nộp gốc](https://github.com/fossbk-spec/hmyt-project/issues/20#issuecomment-6878946794).
- KT1 là `kiem_tra_lan_1.pdf`, bản **CheXchoNet Project Exam Answers** được đại diện nhóm xác nhận. Ngày và link nộp gốc trên Teams/Drive chưa được cung cấp.
- Ngày chuẩn bị: 27/12/2026. SHA cuối được lấy sau commit và kiểm tra; chưa tìm thấy issue theo dõi KT3 của lớp hoặc xác nhận đồng bộ Drive. Hạn nộp phải lấy từ Assignment, không suy từ hạn 12/12 của bộ báo cáo trước.
- Các đường dẫn dưới đây tương đối với `submissions/x_quang_metadata_n17/`. Số trang KT1 là số trang PDF; không đổi nội dung KT1/KT2 để khớp kết quả mới.

## 0. Nối Bài kiểm tra 1 và 2
### 0.1. Truy vết cam kết
| Cam kết | Nguồn | Nội dung đã cam kết | Hiện trạng | Bằng chứng |
|---|---|---|---|---|
| Quần thể, X, Y | KT1 trang 1–2; KT2 C2 | Người lớn 18–90, PA CXR và metadata; nhãn SLVH OR DLV | Giữ target; hệ thống mới dùng ảnh và age/sex | `docs/data_dictionary.md`; `src/completed_20261211/retrain90/fusion_protocol.py:58` |
| Metric và FP/FN | KT1 trang 2; KT2 B1 | PR-AUC chọn mô hình, F2 chọn ngưỡng vì ưu tiên giảm FN | KT2 dùng AP và F2; đợt mới chuyển tiêu chí sang minimax FNR/FPR. Đây là thay đổi cần khai báo | `results/completed_20261211/retrain90/public/dual90_threshold_decision.json:1`; 0.2 |
| Gap tách bệnh nhân | KT1 trang 4, 8; KT2 G2/C3 | Chống leakage, hướng đến đánh giá ngoài | Đã tách 6 vai trò; chưa có external hoặc untouched test mới | `src/completed_20261211/retrain90/fusion_protocol.py:95`; `results/kt3/aggregate_verification.json:1` |
| Gap kết hợp ảnh và metadata | KT1 trang 4; KT2 G1 | So sánh ML, DL, fusion và định lượng lợi ích | Có OOF fusion; candidate CheXpert không qua gate. Chưa chứng minh clinical utility | `results/completed_20261211/chexpert_multitask/public/group_cv_selection.json:1` |
| Gap mất cân bằng, calibration và workload | KT1 trang 2, 4; KT2 G3 | Không chỉ Accuracy/AUC; báo calibration và precision/recall | AP 0,4003; precision 25,84%; FN 86/285, FP 571/1.927. CI calibration mới chưa có | `results/completed_20261211/chexpert_multitask/public/research_decision.json:1` |
| Gap shortcut và subgroup | KT2 G4/C3 | Device ablation, subgroup, Grad-CAM | Đã loại cờ chưa rõ T0 khỏi nhánh mới; chưa có Grad-CAM hoặc subgroup đầy đủ | `src/completed_20261211/retrain90/fusion_protocol.py:152`; B4 |
| Baseline | KT1 trang 4; KT2 B1 | LR, HGB, image-only và fusion đơn giản | LR validation F2 0,5004; image-only lịch sử AUROC 0,7381. Không cùng cohort với đợt mới | `results/validation_metrics.csv:1`; `results/test_metrics.csv:1` |
| Giảm nguy cơ Participants | KT2 C3 | Nêu quần thể/loại trừ, tìm external/temporal cohort | Có mô tả nguồn; chưa external. `cxr_time_offset` không phải ngày lâm sàng tuyệt đối | D2; `docs/data_dictionary.md` |
| Giảm nguy cơ Predictors | KT2 C3 | Kiểm T0 và nhánh age/sex | Loại device/transplant; echo chỉ outcome hoặc auxiliary train-only | `src/completed_20261211/research/research_training.py:24` |
| Giảm nguy cơ Outcome | KT2 C3 | Rà nhãn, xem cửa sổ ghép ngắn hơn và clinician review | Kiểm composite; chưa làm clinician review hoặc cửa sổ ngắn vì thiếu ngày echo | `results/data_audit.json:1`; D3 |
| Giảm nguy cơ Analysis | KT2 C3 | OOF, calibration/threshold riêng, clustered CI, frozen evaluation | Đã tách vai trò và OOF; threshold vẫn là reused development. Chưa đầy đủ CI và test mới | `src/completed_20261211/retrain90/workflow90.py:111`; E3 |

### 0.2. Sổ thay đổi và đính chính
| # | Thay đổi hoặc đính chính | So với | Lý do | Bằng chứng |
|---|---|---|---|---|
| 1 | Từ 5 metadata còn age/sex trong hệ thống giữ lại | KT1 trang 1; KT2 C3 | Device/transplant chưa chứng minh có tại T0 | `src/completed_20261211/retrain90/fusion_protocol.py:152` |
| 2 | Thêm DenseNet-121, giữ EfficientNet-B0 và OOF fusion | KT2 B1 | Thử biểu diễn ảnh mới, tách fit/calibration/threshold | `src/completed_20261211/retrain90/workflow90.py:20` |
| 3 | Từ chọn ngưỡng F2 sang min max(FNR,FPR), rồi thử mục tiêu hai lỗi dưới 20% | KT1 trang 2; KT2 B1 | Đây là thay đổi mục tiêu thử nghiệm; AP vẫn được báo cáo | `src/completed_20261211/retrain90/objective90.py:23`; `src/completed_20261211/research/research_fusion.py:17` |
| 4 | Ảnh mới giữ toàn bộ 224×224 thay resize 256/center crop | KT1 trang 7 | Dùng toàn trường ảnh được phát hành; không gọi đây là cùng protocol cũ | `src/completed_20261211/retrain90/training90.py:15` |
| 5 | Không lấy AUROC 0,7413 cũ và 0,7712 mới để suy trực tiếp gain | KT2 B1 | Khác protocol/cohort; export cũ không ràng buộc n thực thi | `results/colab_results_receipt.json:1`; research_decision.json |
| 6 | KT1 có câu trả lời về yêu cầu ma trận, chưa có ma trận 10 bài đã điền | KT1 trang 3–4 | Giữ nguyên KT1; KT2 A2 bổ sung 12 nguồn. Không gán ngược ma trận KT2 vào KT1 | Hai file KT1 và KT2 trong thư mục này |
| 7 | KT1 nói dùng collection Mendeley, nhưng chưa có bằng chứng thao tác tài khoản | KT1 trang 4 | Chỉ xác minh được `.bib` và nguồn cục bộ | `report/references.bib:1`; B5 |
| 8 | Hash KT2 `1a4546…` là split manifest, `656af7…` là metadata.csv | KT2 C1 | Hai checksum của hai file khác nhau, không tự suy dữ liệu đã đổi | `docs/data_access/checksums_current.json:1` |
| 9 | File cục bộ `chexchonet-1.0.0.zip` không là ZIP hợp lệ | Bộ chuẩn bị 11/12 | Hash một file không chứng minh file là archive ảnh hợp lệ. Image-archive digest chưa xác minh | `results/kt3/metadata_aggregate.json:1`; D5 |
| 10 | Nhánh submit không chứa KT2 trên gd5; khôi phục đúng blob vào vị trí mới | Cấu trúc repo | Đã tích hợp gd5 bằng merge `6ac25207192865faa62dacad402f4dcb16142502` và chuyển file bằng `git mv`; nội dung được đối chiếu với SHA gốc | `results/kt3/preparation_receipt.json:1` |
| 11 | Tỷ lệ 60/20/20 là nhóm xác nhận ngày 27/12 | KT2 B4 là phân công dự kiến | Không coi tỷ lệ hoặc phân công dự kiến là log công việc lịch sử | C3; preparation_receipt.json |

## A. Pipeline end-to-end và tái lập
### A1. Bản đồ pipeline
```mermaid
flowchart LR
 A[CheXchoNet 1.0.0: metadata và JPEG riêng tư] --> B[Kiểm hash và chia theo patient_id]
 B --> C[Train: 50233 ảnh và 17282 bệnh nhân]
 B --> V[branch_val: 2548 ảnh và 925 bệnh nhân]
 C --> M[ML age sex và DenseNet EfficientNet]
 V --> M
 M --> O[fusion_fit: 3956 ảnh và 1296 bệnh nhân; OOF]
 O --> K[Calibration: 2254 ảnh và 741 bệnh nhân]
 K --> T[Threshold: 2212 ảnh và 741 bệnh nhân]
 T --> P[Aggregate JSON và bảng báo cáo]
 B --> H[Historical: 10386 ảnh và 3704 bệnh nhân; đã xem trước]
 P --> X[XAI ảnh, subgroup và external còn thiếu]
```
| Bước | Script/notebook | Đầu vào | Đầu ra | Nhánh | Phụ trách hiện tại |
|---|---|---|---|---|---|
| Kiểm dữ liệu và roles | `src/completed_20261211/retrain90/workflow90.py:46` | metadata.csv và JPEG private | Metadata hash 656af7…; role hash 1e9ec1… | gd7 chuẩn bị | 202414821 |
| Metadata ML | `src/completed_20261211/retrain90/fusion_protocol.py:152` | Age/sex trên train | ML model và comparisons | gd7 chuẩn bị | 202414821 |
| Image DL | `src/completed_20261211/retrain90/training90.py` và notebook Retrain90 | JPEG 224, labels train | Checkpoint hash, epoch 6/7, training_history | gd7 chuẩn bị | 202414821 |
| OOF fusion | `src/completed_20261211/retrain90/workflow90.py:111` | Expert logits, age/sex trên fusion_fit | Logistic C=0,01 và OOF comparisons | gd7 chuẩn bị | 202414821 |
| Calibration/ngưỡng | `src/completed_20261211/retrain90/workflow90.py:145` | Hai vai trò riêng | `results/completed_20261211/retrain90/public/dual90_threshold_decision.json` | gd7 chuẩn bị | 202414821 |
| So sánh CheXpert | `src/completed_20261211/research/research_fusion.py:99` | Hai arm mới và original locked | research_decision.json; candidate không được chọn | gd7 chuẩn bị | 202414821; 202414845 kiểm đầu ra |
| Báo cáo | `report/Current-20261211.md` | JSON aggregate | Kết quả có scope rõ | gd7 chuẩn bị | 202414865 |
| Kiểm số công khai | `src/verify_kt3_aggregate.py` | JSON/CSV và KT1/KT2 | Receipt PASSED | gd7 chuẩn bị | 202414821 |

### A2. Điểm kiểm soát
| Bước phụ thuộc dữ liệu | Fit/chọn trên tập nào | file:dòng |
|---|---|---|
| Median imputer và scaler metadata | Chỉ train, trong Pipeline | `src/completed_20261211/retrain90/fusion_protocol.py:161` |
| Age/sex encoding | Quy tắc cố định, không học thống kê từ evaluation | `src/completed_20261211/retrain90/fusion_protocol.py:58` |
| LR/HGB metadata | Fit train, chọn branch_val | `src/completed_20261211/retrain90/fusion_protocol.py:152` |
| Augmentation | Chỉ training=True trên train, không flip | `src/completed_20261211/retrain90/training90.py:19` |
| Class/patient weights | Tính từ train; không resample evaluation | `src/completed_20261211/retrain90/training90.py` |
| Auxiliary median/IQR | Chỉ train; mask nonfinite/≤0, không loại binary row | `src/completed_20261211/research/research_training.py:24` |
| Fusion scaler và C | Trong từng fold fit của fusion_fit, rồi refit fusion_fit | `src/completed_20261211/retrain90/workflow90.py:111` |
| Sigmoid calibration | Chỉ calibration | `src/completed_20261211/retrain90/workflow90.py:145` |
| Threshold | Chỉ threshold; đã xem nhiều lần, không là test độc lập | `src/completed_20261211/research/research_fusion.py:106` |
| SMOTE/oversampling | Không áp dụng—source dùng weighting, không dùng SMOTE | Hai module training90.py và fusion_protocol.py |

T0 là khi có ảnh và age/sex của examination. Echo measurements và labels không là predictor. Device/transplant chưa rõ T0 được loại khỏi nhánh mới; auxiliary echo chỉ dùng như mục tiêu train. Xem `docs/data_dictionary.md` và `src/completed_20261211/research/research_fusion.py:32`.

Assert kiểm mọi cặp vai trò nằm trong `src/verify_kt3_aggregate.py`, nhánh `--manifest`:
```python
for left, right in combinations(groups, 2):
    assert groups[left].isdisjoint(groups[right]), 'Patient-role overlap'
```
Đã chạy kiểm trên manifest private có 71.589 dòng; không đưa ID vào output. Kết quả: pairwise disjoint, số ảnh và bệnh nhân mỗi role khớp split_summary. `results/kt3/aggregate_verification.json`. Kiểm fail-fast của pipeline gốc nằm ở `src/completed_20261211/retrain90/fusion_protocol.py:95`.

### A3. Tái lập từ clone sạch
- Một lệnh kiểm lại aggregate, chạy tại thư mục nhóm: `python src/verify_kt3_aggregate.py`. Không cần gói ngoài thư viện chuẩn. Lệnh này kiểm arithmetic/cohort/identity KT1–KT2, không train hoặc inference.
- Train lại cần notebook Retrain90 RunAll trong `src/completed_20261211/`, dữ liệu được cấp quyền trên Drive và GPU. Notebook CheXpert cần thêm các private scores/checkpoints của Retrain90. Lần chuẩn bị KT3 chưa chạy lại end-to-end từ clone sạch.
- Runtime CheXpert được nhận: Python 3.13.18, torch 2.14.1+cu130, torchvision 0.29.1+cu130, sklearn 1.6.1, Tesla T4. Seeds Dense=42, Eff=43, CheXpert=20261212. Hai arm 6 epoch, tổng khoảng 80 phút là lịch sử train, không phải runtime tái lập KT3. `results/completed_20261211/chexpert_multitask/public/runtime.json`; source training_config của từng arm.
- `requirements.txt` gốc mô tả môi trường metadata địa phương, không thay cho một lock Colab đã được kiểm cài sạch. B4 ghi Chưa cho yêu cầu tái lập đầy đủ.

| Chỉ số | KT2 B1 | Hiện tại | Chạy lại 27/12 | Chênh lệch và lý do |
|---|---|---|---|---|
| Fusion AUROC | 0,7413; cohort thực thi chưa ràng buộc | 0,771194 trên threshold 2.212 ảnh | Đọc lại JSON, không tính ranking từ raw scores | Không suy gain vì khác protocol/cohort |
| Fusion AP | 0,3172 | 0,400322 | Đối chiếu JSON, không tái ước lượng AP | `results/test_metrics.csv`; research_decision.json |
| Fusion F2 | 0,5258 | 0,520942 từ TP=199, FN=86, FP=571 | Checker tính công thức | Ngưỡng và cohort khác; không so trực tiếp |
| FNR/FPR | Không có counts thực thi | 86/285=0,301754; 571/1927=0,296316 | Arithmetic từ counts | `results/kt3/aggregate_verification.json` |
| Calibration slope/intercept CI | Chưa có | Vẫn chưa có của latest fusion | Không tính do thiếu private score export được cung cấp | Không suy CI từ confusion matrix |

## B. Review
### B1. Review tự động
Base được review: `98fba86d40ace6c059704c0ee6e525e991d26fdb`, nhánh submit hiện có. Ngày chạy: 27/12/2026. Công cụ upstream `1e80ef79b889f1e16d0c65808e73f856088410f0`, scripts v1.0.0. Validate base trả **[PASSED]**. Review base: **28 PASS, 9 WARN, 2 FAIL, 5 MANUAL, 5 NA**.

```bash
python scripts/validate_submission.py submissions/x_quang_metadata_n17
python scripts/review_project.py submissions/x_quang_metadata_n17 --milestone final --online
```
Bảng sau là kết quả công cụ đối với base, không phải điểm của GV hoặc kết quả ở một SHA nộp KT3 chưa tồn tại. Báo cáo review đầy đủ giữ ngoài thư mục nộp.

| Mốc | Tiêu chí | Kết quả tự động | Đạt / Cảnh báo / Lỗi |
|---|---|---|---|
|M0|Cấu trúc & thông tin bài nộp|🟡|3 / 1 / 0|
|M1|Tính cấp thiết & phát biểu bài toán|🟢|1 / 0 / 0|
|M1|Khảo sát y văn (Related Works)|🔴|1 / 0 / 1|
|M1|Thẩm định & khám phá dữ liệu (EDA)|🟢|1 / 0 / 0|
|M1|Kỷ luật Git & báo cáo tuần|🟡|0 / 1 / 0|
|M2|Quy tắc thép chống rò rỉ (Zero-Leakage)|🟢|4 / 0 / 0|
|M2|Kỹ thuật tiền xử lý đặc thù y sinh|🟢|1 / 0 / 0|
|M2|Mô hình Baseline đối chứng|🟢|1 / 0 / 0|
|M2|Quy trình Pull Request & Review|Cần GV xem|0 / 0 / 0|
|M3|Tính sáng tạo & hợp lý của mô hình|Cần GV xem|0 / 0 / 0|
|M3|Nghiên cứu loại bỏ (Ablation Study)|🟡|0 / 1 / 0|
|M3|Kỹ thuật huấn luyện & chống quá khớp|🟢|1 / 0 / 0|
|M3|Theo dõi huấn luyện (MLOps Tracking)|🟡|0 / 1 / 0|
|M4|Hệ thống đa độ đo y tế & khoảng tin cậy|🟢|3 / 0 / 0|
|M4|Khả năng giải thích y khoa (XAI)|🟡|0 / 1 / 0|
|M4|Phân tích lỗi sai (Error Analysis)|🟢|1 / 0 / 0|
|FINAL|Chất lượng bài báo IEEE|🟡|4 / 1 / 0|
|FINAL|Tính tái lập của mã nguồn|🟡|3 / 3 / 0|
|FINAL|Slide & kỹ năng thuyết trình|🟢|1 / 0 / 0|
|FINAL|Vấn đáp phản biện hội đồng|Cần GV xem|0 / 0 / 0|

#### Kiểm lại bộ chuẩn bị KT3
Đã chạy lại cùng công cụ `--milestone final --online` trên bộ chuẩn bị ngày 27/12/2026. Validate trả **[PASSED]**; review trả **29 PASS, 8 WARN, 2 FAIL, 5 MANUAL, 5 NA**. Đây là kiểm working tree, chưa phải một SHA nộp KT3. Không diễn giải PASSED của validator thành đã hoàn thành nội dung học thuật.

| Mốc | PASS | WARN | FAIL | MANUAL |
|---|---|---|---|---|
|M0|3|1|0|0|
|M1|4|1|0|0|
|M2|5|1|0|1|
|M3|2|1|0|1|
|M4|4|1|0|1|
|FINAL|9|3|0|1|

Các check M1.LIT_MATRIX, M3.ABLATION và F.PAPER_STRUCTURE chuyển sang PASS theo nhận dạng của công cụ. Tuy nhiên, nhóm vẫn tự ghi ablation chưa đầy đủ, chưa Grad-CAM và chưa external. Hai FAIL còn lại là I.PHI (nhầm cột tên mô hình) và I.CITATION_INTEGRITY (DataCite DOI, DOI bị cắt bởi regex và một nguồn proceedings không có DOI); giải trình ở B2. Không có PHI thực được nhận diện trong file đó.

### B2. Xử lý phát hiện
| Check | Mức | Bằng chứng | Kết luận | Hành động hoặc giải trình | Người xử lý | Review lại |
|---|---|---|---|---|---|---|
|S.MANIFEST|⚠️|`submission.json:2`|Hạn chế đã biết|Giữ x_quang_metadata; thầy đã cho giữ đề tài tự chọn. Chưa có mã chính thức mới, không tự đổi slug.|202414821| WARN trên working tree; không có commit nộp mới |
|M1.LIT_MATRIX|❌|`report/bai_kiem_tra/kiem_tra_lan_2.md:34`|Thiếu thật ở nhánh submit; KT2 có ma trận trên gd5|Khôi phục KT2 nguyên bản A2 có 12 nguồn vào bộ mới. Không sửa KT1 để thêm ngược ma trận.|202414865| PASS trên working tree; không có commit nộp mới |
|M1.GIT|⚠️|`results/kt3/fork_snapshot.json:1`|Lỗi quy trình thật|Chưa có gd1–gd4/gd6/gd7 trên remote, PR nội bộ hoặc issue tuần. Không tạo lịch sử giả.|202414821| WARN trên working tree; không có commit nộp mới |
|M3.ABLATION|⚠️|`results/completed_20261211/chexpert_multitask/public/research_decision.json:1`|Có một phần; chưa ablation đủ|Bổ sung source và receipts hai nhánh CheXpert, giữ kết quả âm tính. Chưa có subgroup/device ablation kiểm soát đầy đủ.|202414821| PASS trên working tree; không có commit nộp mới |
|M3.TRACKING|⚠️|`results/completed_20261211/chexpert_multitask/public/runtime.json:1`|Thiếu dashboard thật|CSV training_history và runtime receipts có thật; không gọi chúng là link W&B/TensorBoard.|202414821| WARN trên working tree; không có commit nộp mới |
|M4.XAI|⚠️|`src/HW12-15/src/metadata_optimization.py:68`|Thiếu XAI ảnh thật|Permutation importance của age không thay Grad-CAM/SHAP ảnh. Chưa có kết quả để ghi hoàn thành.|202414845| WARN trên working tree; không có commit nộp mới |
|F.PAPER_STRUCTURE|⚠️|`report/Current-20261211.md:1`|Thiếu mục độc lập theo cách nhận dạng công cụ|Related Work có trong Introduction và KT2 A2. Bản mới chỉ dẫn vị trí; chưa chứng nhận đủ toàn bộ cấu trúc IEEE của đề.|202414865| PASS trên working tree; không có commit nộp mới |
|F.REQUIREMENTS|⚠️|`requirements.txt:1`|Thiếu tái lập môi trường hoàn chỉnh|requirements metadata và target Colab khác scope. Runtime receipt không thay một lần cài sạch thành công.|202414821| WARN trên working tree; không có commit nộp mới |
|F.ABS_PATH|⚠️|`src/completed_20261211/retrain90/workflow90.py:28`|Một phần do môi trường Colab; hạn chế thật|/content/drive là mount Colab có chủ ý, nhưng clone sạch vẫn cần DATA_ROOT và dữ liệu được phép. Chưa chạy toàn bộ pipeline mới.|202414821| WARN trên working tree; không có commit nộp mới |
|F.NOTEBOOK_EXEC|⚠️|`results/completed_20261211/retrain90/public/dual90_threshold_decision.json:1`|Hạn chế provenance của notebook|Notebook được xóa output để bảo vệ dữ liệu; receipts công khai chứng minh kết quả đã nhận, không thay saved execution hoặc tái chạy độc lập.|202414821| WARN trên working tree; không có commit nộp mới |
|I.CITATION_INTEGRITY|❌|`results/kt3/doi_verification.json:1`|Dương tính giả đối với DOI dataset; mục thiếu DOI cần giải trình|DataCite xác nhận DOI 10.13026/kp08-ws25 findable, doi.org dẫn về PhysioNet. EfficientNet dùng PMLR97 không được bịa DOI.|202414865| FAIL trên working tree; không có commit nộp mới |


| M2.LEAK_FIT (mới) | ⚠️ | `src/completed_20261211/retrain90/workflow90.py:111,122,132` | Dương tính giả ở scope fit | `fit` được lọc bằng role fusion_fit trước khi tạo x; x[tr] là fold training, x là refit fusion_fit. Calibration/threshold không đi vào bước fit này. Không sửa code để né regex | 202414821 | WARN vẫn còn, có giải trình source |
| I.PHI (mới) | ❌ | `results/kt3/model_selection_scope_audit.json:1` | Dương tính giả | Cột name là tên thuật toán, như logistic/extra_trees, kèm AUROC/AP/utility; không phải họ tên bệnh nhân. File là bảng chọn mô hình aggregate, không có patient_id, examination key hoặc clinical record | 202414821 | FAIL tự động vẫn còn; đã kiểm cấu trúc và ý nghĩa cột |

DOI bị cắt trong lần kiểm lại: công cụ nhận `10.1016/S2589-7500` thay vì DOI đầy đủ `10.1016/S2589-7500(23)00107-3` trong KT2; đồng thời có thể giữ dấu backtick sau DOI dataset. [Phản hồi KT2 của GV](https://github.com/fossbk-spec/hmyt-project/issues/20#issuecomment-6896113532) đã xác nhận DOI Lancet được viết đúng và PhysioNet DOI giải quyết qua doi.org. Đây là giới hạn parser/registration agency, không phải căn cứ xóa nguồn có thật. Mục PMLR thiếu DOI vẫn cần giải trình bằng proceedings URL, không tự tạo DOI.

### B3. Review nội bộ và tự rà soát khi người phụ trách thay đổi
| PR | Tác giả | Reviewer độc lập | Rà soát hiện có | Sửa và kiểm chứng | Trạng thái yêu cầu B3 |
|---|---|---|---|---|---|
| [PR #1](https://github.com/pthaianh2006-rgb/hmyt-project/pull/1) | pthaianh2006-rgb | Chưa có | Đại diện tự rà soát với Codex: assert bị bỏ dưới -O; receipt cũ và đường dẫn receipt trùng input | Bản hoàn thiện trên gd7; tests/test_kt3_optimized.py; docs/solo_technical_review.md | Chưa đạt reviewer khác tác giả; không ghi hai thành viên đã review |
| [PR #2](https://github.com/pthaianh2006-rgb/hmyt-project/pull/2) | pthaianh2006-rgb | Chưa có | Codex hỗ trợ kiểm manifest exact roles/keys; bổ sung từ chối header CSV trùng | src/verify_kt3_aggregate.py:16; tests/test_kt3_manifest.py; results/kt3/solo_review_receipt.json | Chưa có comment độc lập dẫn tới commit sửa; tự review không thay thế yêu cầu này |

Ngày 28/12, đại diện thông báo hai thành viên còn lại đã rút và yêu cầu tự đảm nhiệm phần hoàn thiện. Đây là thông tin tự khai hiện tại, chưa phải chấp thuận đổi nhóm hay miễn yêu cầu của giảng viên. 13 test methods đã qua ở normal và -O; kiểm aggregate công khai và identity KT1/KT2 vẫn qua. Đây là tự rà soát kỹ thuật có AI hỗ trợ, không phải independent peer review. Phát hiện, lệnh và giới hạn nằm trong docs/solo_technical_review.md.

PR final của toàn bộ đồ án là [upstream #52](https://github.com/fossbk-spec/hmyt-project/pull/52), đang draft. KT3 được xác nhận bằng comment tại issue #50; không mở thêm PR riêng để nộp KT3.

### B4. Biomedical Reproducibility Checklist
| Mục | Đạt/Chưa | Bằng chứng | Kế hoạch nếu Chưa |
|---|---|---|---|
| Quyền dùng dữ liệu, nguồn/version/link, không định danh | Chưa đầy đủ | CheXchoNet 1.0.0/DataCite; không public patient rows; DUA cá nhân chưa cung cấp | 202414821 xác nhận quyền thành viên riêng tư |
| Chia bệnh nhân và assert | Đạt cho manifest đã kiểm | fusion_protocol.py:95; aggregate_verification.json | Không áp dụng—không công khai patient ID |
| Train-only preprocessing | Đạt, có scope phân tầng | fusion_protocol.py:161; workflow90.py:111; research_training.py:24 | Không gọi fusion_fit là train ảnh |
| Seeds | Đạt | workflow90.py ARMS; research_training.py CONFIG | Không áp dụng—không tuyên bố bitwise deterministic GPU |
| Requirements cố định và lệnh chạy hết | Chưa | Requirements có nhiều scope; RunAll phụ thuộc Drive private | Kiểm cài sạch với authorized data; A3 chỉ tái lập aggregate |
| Sens/Spec/F1/AUROC/AP và 95% CI | Chưa | Latest counts/AUC/AP có; CI đầy đủ của latest chưa có | Không lấy CI metadata cũ gán cho fusion |
| XAI và phân tích lỗi | Chưa | Có permutation age ở metadata; chưa Grad-CAM hoặc failure-case ảnh đầy đủ | 202414845 phụ trách kiểm; không ghi đã chạy |
| Số truy vết output | Đạt cho latest aggregate | research_decision.json; dual90_threshold_decision.json; checker | Không áp dụng—không gán cohort cũ bị thiếu |
| Bib và DOI xác minh | Chưa đầy đủ | DataCite DOI hợp lệ; PMLR không có DOI; bib cũ 8 nguồn khác KT2 matrix 12 | Đồng bộ bib với các nguồn đã có trong KT2, không bịa DOI |
| AI Disclosure và log | Đạt cho bản soạn KT3 | Phần F; `docs/ai_disclosure_log.md` | Nhóm đọc và giải thích khi vấn đáp |

### B5. Review lại y văn
KT1 trang 3 mô tả 8 trường nhưng chưa chứa ma trận đã điền; KT2 A2 chứa 12 nguồn. Không đủ dữ liệu để lập danh sách thêm/bỏ theo từng dòng KT1. Đính chính ở 0.2 thay vì dựng ma trận KT1 giả.

Có 3 PDF hợp lệ cục bộ đủ một claim số: paper 2, 5, 11. Chọn thứ tự bằng `random.Random(42).sample([2,5,11],3)` → 11, 2, 5. Đây không phải lấy mẫu trên cả 12 bài; file Bhave cục bộ không đọc được như PDF nên bị loại trước chọn. PDF tham khảo giữ trên Drive, không đưa vào bộ repo.

| Bài KT2 | Số liệu kiểm lại | PDF gốc | Khớp? |
|---|---|---|---|
| 11 Collins 2024 | 27 main items | Trang PDF 7 | Có; literature_recheck.json |
| 2 Pal 2025 | ViT AUROC 0,816 [0,781–0,850] | Trang PDF 7, Results/Table 1 | Có; khác target và prevalence N17 |
| 5 MetaCheX preprint | 0,85538 → 0,88205 mean AUROC | Trang PDF 4, Table I | Có; không phải echo-defined composite |

Online review báo DOI dataset không có trên Crossref: DataCite và doi.org đã xác minh `10.13026/kp08-ws25` ở trạng thái findable. EfficientNet có URL proceedings PMLR 97; không tạo DOI giả. `results/kt3/doi_verification.json`.

N17 AUROC 0,7712/AP 0,4003 không so như leaderboard với Bhave 0,80 internal, Pal SLVH balanced hoặc MetaCheX đa nhãn. N17 dùng repeated development, nguồn PA/echo và chưa có external. Xem KT2 A2 và research_decision.json.

## C. Quản lý dự án
### C1. Kế hoạch so với thực tế
| Việc | Phụ trách KT2 / hiện tại | Mốc | Dự kiến KT2 | Thực tế | Bằng chứng | Lệch và lý do |
|---|---|---|---|---|---|---|
| Audit, baseline, old fusion | Nhóm / 202414821 | M3 | Có trước 01/11 | Commit 01/11 | cac2f3403970f49a9da30037ee3268bdc5aa34e2 | Không áp dụng—bằng chứng có trước KT2 |
| KT2 literature | Đề xuất 202414865 / giữ | M3 | 11–13/11 | Commit 11/11, comment 14/11 | SHA KT2 và comment gốc | Soạn trong mốc; comment trễ, thầy đã ghi nhận |
| Khôi phục cohort/checkpoint cũ | Đề xuất 202414845 / 202414821 | M3 | 13/11 | Chưa chứng minh recovery run KT2; run mới có hash | Retrain90 receipts | Không lấy run mới làm ngày xong recovery run cũ |
| Tách fusion/calibration/threshold | 202414821 | M4 | 18/11 | Code HW12 có ở commit 22/11; run mới có receipt 11/12 | 98fba86…; workflow90.py | Code có bằng chứng muộn 4 ngày; ngày thực thi chính xác chưa log |
| Untouched evaluation và CI/calibration | Đề xuất 202414821+202414865 | M4 | 23/11 | Chưa hoàn thành đầy đủ | research_decision.json: independent_validation=false | Trễ/chưa xong; bootstrap nội bộ không thay test mới |
| Device ablation, subgroup, Grad-CAM | Đề xuất 202414845 / phối hợp 202414821 | M4 | 24/11 | Đã dùng age/sex; subgroup/Grad-CAM chưa có | fusion_protocol.py; B4 | Không ghi toàn bộ task hoàn thành |
| External/temporal access | Nhóm+GV / 202414821 | M4 | 24/11 | Chưa có cohort độc lập | KT2 feedback; E3 | Thiếu ngày/site cần thiết |
| Freeze report/slides | Nhóm / 202414865+202414845 | Final | 13/12 | Bộ local hoàn thiện 11/12; Drive chưa xác minh | report/Current-20261211.md | Local sớm 2 ngày; không đồng nghĩa đã nộp |
| KT3, DMP, dictionary, review | 202414821 chính | KT3 | Phát sinh từ đề 21/12 | Soạn 27/12; chưa có SHA nộp | preparation_receipt.json | Hạn Assignment chưa cung cấp |

### C2. Kỷ luật Git
| Nhánh | Có trên remote 27/12? | SHA cuối |
|---|---|---|
| gd1-proposal | Chưa có | Không có SHA; fork_snapshot.json |
| gd2-dataset-eda | Chưa có | Không có SHA; fork_snapshot.json |
| gd3-preprocessing | Chưa có | Không có SHA; fork_snapshot.json |
| gd4-baseline | Chưa có | Không có SHA; fork_snapshot.json |
| gd5-proposed-model | Có | 9ba640266d7170bc37385fa0e8da931af91dcb98 |
| gd6-evaluation-xai | Chưa có | Không có SHA; fork_snapshot.json |
| gd7-ieee-paper | Đã tạo trong đợt hoàn thiện này | SHA cuối ghi tại xác nhận nộp; không tính là nhánh đã tồn tại ở các mốc cũ |

- Issue tuần trên fork: **0/15 tuần** theo API. Mẫu số 15 là khung môn học, không phải ghi nhận 15 lần trễ. Báo cáo Drive/Teams chưa đối chiếu nên không suy nhóm không làm việc.
- Base submit có 2 commit chạm thư mục nhóm, 1 đúng quy ước → **50%**. Lệnh: `git log origin/submit/x_quang_metadata-n17 --format=%s -- submissions/x_quang_metadata_n17`, đếm regex `^[a-z]+\([^)]+\): .+`. Commit KT2 ở nhánh gd5 được thống kê riêng.
- `git shortlog -sn origin/submit/x_quang_metadata-n17 -- submissions/x_quang_metadata_n17` → **2 commit alias N17**. Không ánh xạ tài khoản chung sang ba MSSV. `results/kt3/git_statistics.json`.

### C3. Vai trò và đóng góp
Snapshot tự khai 27/12 là 202414821 60%, 202414865 20%, 202414845 20%; không phải tỷ lệ rút từ Git hay bằng chứng từng sản phẩm đã được mỗi người hoàn thành. Giữ snapshot để truy vết, không sửa KT1/KT2 và không quy lại đóng góp cả kỳ khi chưa có minh chứng.

Theo thông báo hiện tại của đại diện ngày 28/12, hai thành viên còn lại đã rút khỏi phần làm tiếp. Phần hoàn thiện từ thời điểm thông báo được giao lại như sau; chưa có xác nhận điều chỉnh nhóm của GV:

| Vai trò CRediT hoặc điều phối | Phụ trách hoàn thiện hiện tại | Sản phẩm | Bằng chứng |
|---|---|---|---|
| Methodology, Software, Formal analysis, Data Steward | 202414821, có Codex hỗ trợ | Checker, tests, kiểm aggregate, quản lý dữ liệu | src/verify_kt3_aggregate.py; results/kt3/solo_review_receipt.json |
| Investigation, Writing original draft | 202414821, có AI hỗ trợ tổng hợp | Hoàn thiện KT3, phụ lục, tài liệu y văn đã có; không giả định chạy nghiên cứu mới | report/bai_kiem_tra/kiem_tra_lan_3.md; docs/solo_technical_review.md |
| Visualization, Validation, Writing review | 202414821, có AI hỗ trợ | Poster, bản gộp, PDF, tự rà soát code và soát hồ sơ | Hồ sơ final Drive; docs/solo_technical_review.md; không có độc lập peer review |
| Project administration | 202414821 | Chốt SHA, SSoT và liên hệ GV về giới hạn review | README và comment xác nhận tại issue #50; bản nháp email chưa gửi |

### C4. Rủi ro và nhật ký quyết định
| Rủi ro KT2 B5 | Điều đã xảy ra | Cách xử lý | Bằng chứng |
|---|---|---|---|
| Thiếu cohort/predictions Colab cũ | Old export vẫn thiếu ràng buộc | Giữ hạn chế; thêm run mới có receipts | colab_results_receipt.json; research_decision.json |
| Reuse validation | Đã tách roles, threshold vẫn xem lại | Ghi reused development, không independent test | workflow90.py; research_decision.json |
| Metadata hạn chế và device T0 | Không có xét nghiệm máu; device chưa rõ T0 | Chỉ age/sex, không dùng echo làm X | fusion_protocol.py; data_dictionary.md |
| External không có | Chưa có cohort ghép đúng nhãn | Không thế bằng CheXpert/NIH khác nhãn | KT2 feedback; E3 |
| Topic ngoài ngân hàng | Online warning còn | Giữ slug, chờ mã GV xác nhận | S.MANIFEST; submission.json |

| Ngày có bằng chứng | Quyết định | Phương án cân nhắc | Lý do | Bằng chứng |
|---|---|---|---|---|
| 22/11, code trong commit | Tách các vai trò validation | Reuse val hoặc OOF/calibration/threshold riêng | Giảm leakage học/tuning | 98fba86…; workflow90.py |
| 11/12, receipt | Giữ original_locked | Fusion cũ hoặc CheXpert candidate | Gain 0,00389; CI [−0,00349; 0,01062], không qua gate | group_cv_selection.json |
| 27/12, audit | Không dùng hash file .zip để xác nhận image archive | Tin tên file hoặc kiểm format | File không là ZIP, metadata hash xác minh riêng | checksums_current.json |

Rủi ro còn lại: chưa PR review thật, external/XAI/CI thiếu, chưa khóa SHA/issue KT3, quyền DUA cá nhân và Drive chưa xác nhận. Xem fork_snapshot.json và E3.

## D. Quản lý dữ liệu nghiên cứu
### D1. Vòng đời dữ liệu
| Giai đoạn/lớp ngang | Nhóm đã làm | Bằng chứng | Khoảng trống |
|---|---|---|---|
| 1. Lập kế hoạch/DMP | DMP cụ thể ở D2; target/T0 được định nghĩa | KT1 trang 1–2; D2 | DMP viết sau, không gọi là đã tiên định |
| 2. Thu thập | Dùng nguồn CheXchoNet 1.0.0 | metadata hash 656af7… | Ngày download và DUA cá nhân thiếu; archive .zip không hợp lệ |
| 3. Xử lý/làm sạch | Kiểm binary/composite/key; mask auxiliary train | fusion_protocol.py; research_training.py | Chưa có clinical review của nhãn/ảnh |
| 4. Chuẩn hóa | JPEG 224, CSV, đơn vị cm/năm, dictionary | docs/data_dictionary.md | Chưa FHIR/LOINC, không tuyên bố liên thông lâm sàng |
| 5. Phân tích/tái lập | Roles, OOF, receipts, aggregate checker | workflow90.py; A3 | Chưa end-to-end GPU rerun từ clone sạch |
| 6. FAIR/chia sẻ | Public code/aggregate/hash; raw giữ riêng | docs/data_and_evidence.md | Không public scores/weights; quyền reuse cần DUA |
| 7. Lưu trữ/hủy an toàn | Raw/derived ở local/Drive cấp quyền; kế hoạch D2 | D2.4 | Chưa có log thử khôi phục hoặc ngày hủy được duyệt |
| Quản trị | 202414821 là Data Steward hiện tại | C3; preparation_receipt.json | Chưa có chính sách ký trước đó |
| Bảo mật/riêng tư | Không export ID/ảnh/raw predictions; clear output notebook | File inventory; D3 | Chưa có scan EXIF/burned-in text hoàn tất |
| Pháp lý/đạo đức | Giữ nguồn, DUA/License 1.5.0; không bịa approval | checksums_current.json | DUA cá nhân chưa cung cấp; không suy từ có file |
| Data Steward | 202414821 phụ trách DMP/checksum/quyền share | C3; D2.6 | Giám sát định kỳ mới là kế hoạch, chưa có chuỗi issue lịch sử |

### D2. DMP rút gọn
1. **Loại dữ liệu.** Nguồn thứ cấp gồm 71.589 JPEG 224×224 của 24.689 bệnh nhân và metadata.csv 15.984.589 byte; có 9.861 ảnh composite dương. Dẫn xuất gồm split/roles, tensor chuẩn hóa, expert scores, checkpoint `.pt`, fusion/calibrator `.joblib`, JSON/CSV metrics. Dung lượng toàn bộ ảnh và weights chưa kiểm đếm đủ; không lấy file `.zip` hỏng 4.472.388 byte làm dung lượng dataset. Bằng chứng: metadata_aggregate.json và checksums_current.json.
2. **Công cụ, phần mềm, code.** Python, torch/torchvision, pandas, NumPy, sklearn; phiên bản Colab được ghi trong `results/completed_20261211/chexpert_multitask/public/runtime.json`. Source và checkpoint hashes ở receipts. Checker aggregate dùng Python ≥3.9 và thư viện chuẩn. RunAll cần Drive được cấp quyền và T4. Requirements metadata khác scope Colab; chưa xác nhận cài sạch toàn pipeline. Bằng chứng: A3 và source completed.
3. **Chuẩn dữ liệu.** Dùng JPEG, UTF-8 CSV/JSON, khóa patient_id+cxr_filename, đơn vị cm/năm và mã 0/1. Dictionary bao phủ metadata dùng cho nhãn, input, ghép và chia tập. DICOM/FHIR/LOINC/SNOMED/OMOP: Không áp dụng—nguồn phát hành JPEG/CSV, dự án chưa tích hợp EHR. Hệ quả: chưa có mapping liên thông lâm sàng; không tái tạo DICOM gốc hoặc suy kích thước tim cm từ 224 pixel. Bằng chứng: `docs/data_dictionary.md`.
4. **Bảo tồn, kho, thời hạn.** Code/aggregate nằm trong fork, định danh bằng commit/hash. Raw, patient manifests, scores và weights giữ ở local/Drive có quyền; chỉ code, documentation, aggregate và hash được chia sẻ công khai. Đề xuất giữ public code tại SHA nộp; raw/derived cấp quyền chỉ giữ khi còn mục đích và quyền DUA. Ngày kết thúc/hủy cụ thể chưa được nhóm/GV/provider xác nhận; Data Steward phải chốt và lập log hủy hoặc lưu trữ trước khi đóng dự án. Chưa khẳng định việc hủy hoặc kiểm thử backup đã xảy ra. Bằng chứng: preparation_receipt.json; docs/data_and_evidence.md.
5. **Truy cập, tái sử dụng, riêng tư.** Nguồn là https://physionet.org/content/chexchonet/1.0.0/; Restricted Health Data Use Agreement/License 1.5.0. Mã xác nhận DUA cá nhân chưa được cung cấp. Dữ liệu nguồn khử định danh nhưng patient hash và filename vẫn là khóa liên kết cần bảo vệ. Rủi ro ảnh gồm burned-in text, EXIF, thời gian, đặc điểm hiếm và liên kết lượt chụp; chưa có receipt OCR/EXIF scan hoàn tất. Biện pháp đã áp dụng: không đưa ảnh/row/private predictions vào repo công khai hoặc công cụ AI; clear notebook outputs; chia sẻ aggregate riêng. Chia sẻ raw cần quyền DUA từng người; không chia sẻ credential. Bằng chứng: dictionary và checksums_current.json.
6. **Giám sát.** 202414821 làm Data Steward; 202414865 rà documentation, 202414845 kiểm đầu ra. Trước mỗi push: validate, kiểm aggregate, đối chiếu identity KT2, soát hash và dữ liệu bị cấm công khai, lưu issue/checklist thay đổi quyền. Mỗi mốc cần kiểm backup khôi phục và quyền Drive. Đây là kế hoạch giám sát hiện tại; chưa có chuỗi issue audit lịch sử để gọi là đã thực hiện. Bằng chứng: C2/C3 và preparation_receipt.json.

Căn cứ: [Chương 1 RDM](https://fossbk-spec.github.io/biomedical-rdm-course/course/book/ch01.html), đọc 27/12/2026. DMP này không thay thế xác nhận quyền sử dụng dữ liệu. Sáu thành tố được giữ gọn; bảng biến đầy đủ nằm riêng ở D3.

### D3. Protocol – DMP – CRF và từ điển dữ liệu
| Vai trò | Tài liệu của nhóm |
|---|---|
| Protocol | KT1 trang 1–2, 7–8; report/Current-20261211.md; frozen_training_plan.json trong receipts |
| DMP | Phần D2 của KT3, ngày soạn 27/12, không backdate |
| CRF/bảng biến | Không thu thập CRF mới; metadata.csv là bảng quan sát do nguồn phát hành. Dữ liệu riêng, không dán dòng vào bài |
| Dictionary | `docs/data_dictionary.md`; đủ tên, định nghĩa, kiểu, đơn vị, mã hóa, T0, nguồn, % thiếu. Thống kê: results/kt3/metadata_aggregate.json |

### D4. Truy vết nguồn gốc
```mermaid
flowchart TD
 A[Source: 71589 ảnh và 24689 bệnh nhân] --> B[Local metadata: 71589 ảnh và 24689 bệnh nhân]
 B --> T[Train: 50233 ảnh; 17282 bệnh nhân; 6840 dương]
 B --> V[Val: 10970 ảnh; 3703 bệnh nhân; 1609 dương]
 B --> H[Historical test: 10386 ảnh; 3704 bệnh nhân; 1412 dương]
 V --> V1[branch_val: 2548 ảnh; 925 bệnh nhân; 341 dương]
 V --> V2[fusion_fit: 3956 ảnh; 1296 bệnh nhân; 669 dương]
 V --> V3[calibration: 2254 ảnh; 741 bệnh nhân; 314 dương]
 V --> V4[threshold: 2212 ảnh; 741 bệnh nhân; 285 dương]
```
Các role cộng đúng 71.589 ảnh, 24.689 bệnh nhân và 9.861 ảnh dương. Tổng val là 3.703 bệnh nhân, phù hợp KT2 B1. Không loại dòng evaluation để nâng metric. `results/completed_20261211/retrain90/public/split_summary.json`; aggregate_verification.json.

- metadata.csv SHA-256: `656af761d7d21924d3a52e18e8fcd58fc98e3dea6b290f90ea11a87097b97184`.
- Role hash LF: `1e9ec1209af40c8e3582f1eb3a3cdfa36a24fa64b0c1fcce2f34da9f5b13c425`.
- Cohort keys+roles+labels: `834ad87d0049d3b74d8e2ee4f12d5d786290a3bddad53cdf83c5e3207a738699`.
- Hash KT2 C1 thuộc manifest khác file; không suy dữ liệu đổi chỉ từ hai hash khác nhau. Image-archive checksum vẫn chưa được xác minh. `docs/data_access/checksums_current.json`.

| Quyết định làm sạch | Số mẫu ảnh hưởng | file:dòng | Lý do |
|---|---|---|---|
| Composite phải bằng SLVH OR DLV | 0 lỗi ở audit gốc | results/data_audit.json; fusion_protocol.py:58 | Ngăn nhãn không nhất quán |
| Không có patient overlap | 0 giao giữa mọi cặp role của manifest kiểm lại | fusion_protocol.py:95; verify_kt3_aggregate.py | Ngăn leakage do repeated images |
| Mask auxiliary ≤0/nonfinite | 2 lvpwd, 1 lvidd ở train; 0 binary row bị loại | research_training.py:24; training_config.json hai arm | Không học regression target bất hợp lệ; không đổi binary label |
| Không tự loại ngoại lai lâm sàng | 0 dòng bị loại bởi luật mới KT3 | metadata_aggregate.json; dictionary | Chưa có thẩm định lâm sàng để đặt ngưỡng |
| Đính chính archive | 1 file đuôi .zip không hợp lệ; không loại ảnh đã giải nén | checksums_current.json | Phân biệt hash với file validity |

### D5. Lỗi thượng nguồn
Lỗi thật: bộ chuẩn bị 11/12 ghi checksum của `chexchonet-1.0.0.zip` nhưng chưa kiểm file có thực sự là ZIP. Ngày 27/12, mở bằng zipfile báo BadZipFile và `zipfile.is_zipfile` trả false. Gốc ở giai đoạn thu thập/provenance, không phải lỗi số học metric. Xem checksums_current.json và metadata_aggregate.json.

Đã đính chính phạm vi hash; giữ metadata hash và receipts. Train đã dùng thư mục ảnh giải nén; chưa có bằng chứng file archive hỏng này làm thay đổi kết quả train. Chi phí sửa: một file checksum và nội dung đính chính KT3; chưa có commit sửa đã push, giờ công không được theo dõi nên không ghi số giả. DMP D2.1/D2.4 lẽ ra phải yêu cầu kiểm format và inventory trước khóa provenance.

## E. Tổng hợp và tự thẩm định
### E1. Chuỗi lập luận
| Câu hỏi KT1 | Gap | Phương pháp | Kết quả và CI | Hạn chế |
|---|---|---|---|---|
| Ảnh+metadata có hỗ trợ sàng lọc SLVH/DLV? | Fusion, KT1 trang 4/KT2 G1 | Dense/Eff/age-sex OOF fusion | AP 0,4003; AUROC 0,7712; CI latest chưa có | Reused threshold; chưa chứng minh clinical utility; research_decision.json |
| Giảm FN khi mất cân bằng? | Metric, KT1 trang 2/KT2 G3 | AP theo KT1; đợt mới thử minimax | FNR 30,18%; FPR 29,63%; F2 từ counts 0,520942; CI chưa có | Không đạt hai lỗi dưới 20%; khác luật chọn ngưỡng KT1 |
| Patient-level split có đủ tổng quát hóa? | KT1 trang 4/KT2 G2 | Sáu role tách bệnh nhân | Metadata cũ AUROC 0,5220 [0,4547–0,5882] | CI này chỉ model metadata cũ, không gán cho fusion 0,7712; chưa external |

Kết quả trả lời ở mức **thử nghiệm nội bộ**: image training và fusion đã có output, nhưng chưa trả lời được hiệu quả lâm sàng hoặc vận hành ngoài quần thể nguồn. Chưa có paired CI cho fusion so với image-only trên cohort độc lập; không khẳng định giả thuyết hỗ trợ của metadata đã được chứng minh.

### E2. PROBAST+AI lần 2
| Miền | KT2 C3 | Hiện nay | Lý do thay đổi | Bằng chứng |
|---|---|---|---|---|
| Người tham gia/nguồn | Cao về applicability population-wide | Vẫn cao về applicability; selection bias chưa giải quyết | Chỉ PA/echo selected US, chưa external | KT1 trang 1; dictionary; research_decision.json |
| Biến dự báo | Chưa rõ | Giảm lo ngại T0 cho age/sex; không tự chấm tổng thể thấp | Loại device; echo chỉ auxiliary train | fusion_protocol.py:152; research_training.py:24 |
| Kết cục | Chưa rõ | Vẫn chưa rõ | Check composite không xác minh accuracy lâm sàng, echo lag hoặc blinding | data_audit.json; dictionary |
| Phân tích | Cao | Vẫn cao cho kết luận tổng quát | OOF/tách role giảm reuse fit; threshold đã xem nhiều lần, thiếu test mới/CI đủ | workflow90.py:111,145; research_decision.json |

### E3. Ba điểm yếu lớn nhất
| # | Điểm yếu | Bằng chứng | Ảnh hưởng | Sửa trước Final? |
|---|---|---|---|---|
| 1 | Thiếu untouched evaluation và CI latest | independent_validation=false; private scores không được cung cấp trong export | Không khẳng định generalization/clinical utility | Có thể tính CI nếu có scores cấp quyền; không tự tạo external mới |
| 2 | Review độc lập chưa đáp ứng sau thay đổi người phụ trách | Hai PR nháp đã mở; đại diện thông báo hai người rút; docs/solo_technical_review.md | Tự review có AI không đáp ứng reviewer khác tác giả | Đề nghị GV xem xét cách đánh giá phù hợp; chưa có ngoại lệ được chấp thuận |
| 3 | Thiếu XAI ảnh/subgroup và DUA/provenance đầy đủ | B4; checksums_current.json; dictionary | Chưa giải thích failure modes và quyền reuse đầy đủ | Nêu giới hạn ngay; phân tích thêm cần dữ liệu/weights có quyền |

## F. Khai báo dùng AI
| Công cụ | Dùng cho phần nào | Nhóm kiểm chứng lại bằng cách nào |
|---|---|---|
| OpenAI Codex/ChatGPT | Sơ đồ, soạn KT3/DMP/dictionary, tìm dẫn chứng, viết aggregate checker | Đối chiếu blob KT2, identity KT1, counts JSON, hash metadata và patient roles, file:dòng, validator/reviewer thật. Nhóm cần đọc và giải thích khi vấn đáp |
| GitHub connector/API | Đọc branches, PR/issues, comment nộp KT2 | Receipt 27/12; không tự tạo reviewer/PR/comment thay người |
| AI hỗ trợ report/slides trước đây | Tổng hợp, chỉnh ngôn ngữ, hỗ trợ code | Không xem AI output là clinical data; không có GPU training mới trong lần KT3; docs/ai_disclosure_log.md |

## Phần thưởng
- maDMP: chưa claim +0,5; D2 là DMP văn bản, chưa có RDA maDMP được validate JSON Schema.
- Review chéo: chưa có nhóm được phân công và review thật; không viết review giả để claim +0,5.

## Những việc còn phải chốt trước nộp
1. Xác nhận ngày/link KT1 gốc trên Teams/Drive; file KT1 đã được đại diện nhóm chọn và giữ nguyên.
2. Đã tích hợp gd5 và chuyển KT2 bằng `git mv`; kiểm lại diff tại SHA cuối, giữ nguyên nội dung KT1/KT2.
3. Hoàn thành review nội bộ thật; chốt nhánh gd6/gd7 và chạy công cụ tại commit sẽ nộp.
4. Nội dung được đưa lên nhánh gd7 của fork trong đợt này. Xác nhận issue KT3/hạn Assignment và đồng bộ Drive `02 Report/Bai kiem tra/` còn cần đối chiếu; không đăng vào issue KT2 thay thế.

## Cập nhật thực hiện sau khi nhóm yêu cầu đưa lên fork

Nhánh gd5 đã được tích hợp vào gd7 bằng merge `6ac25207192865faa62dacad402f4dcb16142502`; KT2 được chuyển bằng `git mv` và kiểm byte-exact. Đây là thao tác chuẩn bị hồ sơ hiện tại, không phải PR review của thành viên khác. Không tạo reviewer, comment review hoặc lịch sử tuần giả. Mọi bảng snapshot 0 PR/0 issue tuần và nhánh cũ ở trên mô tả trạng thái trước đợt hoàn thiện, không phải hoạt động diễn ra sau khi công bố bộ này. Chưa tìm thấy issue xác nhận KT3 của lớp; không mở PR nộp bài này vào upstream.

### Rà soát phạm vi dữ liệu trước công bố
Bảng model_selection.csv của Feature20 chứa 9 dòng tên thuật toán, không có dòng bệnh nhân; cột name bị công cụ hiểu nhầm. Bản công khai lược bỏ bảng CSV không thiết yếu này, giữ biên bản `results/kt3/model_selection_scope_audit.json` và các kết quả aggregate khác. Đây là thay đổi giảm dữ liệu công bố, không đổi kết quả train hoặc sửa KT1/KT2.

Sau khi lược bỏ bảng không thiết yếu, công cụ đã được chạy lại: validator PASSED; review online 30 PASS, 8 WARN, 1 FAIL, 5 MANUAL, 5 NA; I.PHI chuyển PASS và không có critical finding. FAIL còn lại là kiểm citation có giới hạn parser/registration agency đã giải trình ở B2. Không diễn giải kết quả tự động thành đã hoàn thành PR nội bộ, XAI hoặc external validation.


## Cập nhật hoàn thiện ngày 28/12 sau thay đổi người phụ trách

Các snapshot 0 PR hoặc chưa có issue KT3 ở các phần trước mô tả thời điểm soạn 27/12. Hiện đã có hai PR nháp nội bộ, PR final upstream #52 và comment xác nhận tại https://github.com/fossbk-spec/hmyt-project/issues/50#issuecomment-8143466979; comment được sửa SHA khi chốt bản cập nhật, không đăng lần hai. Drive đã có poster, bản gộp ba bài, phụ lục riêng và slide/report PDF cùng bản nguồn; cập nhật này tiếp tục đồng bộ bản KT3 mới và bản gộp. Trạng thái Turn in Teams và gửi reply-all chưa được xác minh.

Codex hỗ trợ kiểm chứng và sửa lỗi thật, 13 test methods qua normal/-O; không ghi hai thành viên còn lại đã review và không tạo bằng chứng thay họ. Không có huấn luyện hoặc đánh giá mô hình mới, không thay đổi kết quả chính. KT1 và KT2 giữ nguyên từng byte. Giới hạn independent review vẫn giữ rõ ở B3.
