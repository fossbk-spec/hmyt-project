# TRANSCRIPT THUYẾT TRÌNH — ĐỒ ÁN HỌC MÁY (PTB-XL MI LOCALIZATION)

**Trường:** Đại học Bách khoa Hà Nội (HUST)
**Nhóm thực hiện:** Đoàn Gia Bảo (202414827) · Hoàng Gia Huy (202414843)
**Tổng thời lượng dự kiến:** ~16 phút trình bày + 5–10 phút Q&A
**Phân vai:** Đoàn Gia Bảo (Slides 1–6, 13–14, 17) | Hoàng Gia Huy (Slides 7–12, 15–16)

---

## Slide 01: Trang bìa  *(Người trình bày: Đoàn Gia Bảo · ~0:45)*

Xin chào thầy/cô và các bạn. Nhóm chúng em gồm Đoàn Gia Bảo (202414827) và Hoàng Gia Huy (202414843). Hôm nay nhóm xin trình bày báo cáo đồ án môn Học máy: Định vị Nhồi máu Cơ tim Đa nhãn Đuôi dài trên bộ dữ liệu PTB-XL, kế thừa trực tiếp từ giai đoạn Phân tích Thống kê Y sinh trước đó và mở rộng sâu sang học máy hiện đại, mạng nơ-ron đa nhiệm nhận thức giải phẫu Tab-AMTL, Stacking đa nhãn và hiệu chuẩn xác suất.

## Slide 02: Lộ trình & Cầu nối từ Thống kê  *(Người trình bày: Đoàn Gia Bảo · ~0:50)*

Tiếp nối kết quả Thống kê Y sinh trước đó trên cohort 5,288 bản ghi MI từ 4,514 bệnh nhân, báo cáo hôm nay đi theo lộ trình 6 phần rõ ràng. Ở pha trước chúng ta đã xác định tỷ lệ mất cân bằng cực lớn 157.4 trên 1 và 21.86% đa nhãn. Ở pha Học máy này, nhóm giải quyết tận gốc 3 điểm nghẽn thông qua kỹ thuật đặc trưng giải phẫu, 4 họ GBDT, mạng đa nhiệm Tab-AMTL, Stacking đa nhãn, hiệu chuẩn xác suất và đánh giá nghiêm ngặt trên Test Fold 10 bị khóa kín.

## Slide 03: Phân bố đuôi dài & 3 nút thắt ML  *(Người trình bày: Đoàn Gia Bảo · ~1:00)*

Nhìn vào hai biểu đồ EDA kế thừa từ pha Thống kê: bên trên là phân bố đuôi dài cực đoan từ IMI chiếm hơn 50% xuống PMI chỉ 17 ca toàn bộ dữ liệu; bên dưới là ma trận đồng xuất hiện với ASMI và IMI xuất hiện cùng nhau tới 588 lần. Baseline OvR 144 đặc trưng gặp 3 nút thắt lớn: sụp F1 ở nhãn hiếm IPMI và IPLMI, bỏ qua tương quan chéo giữa các nhãn, và xác suất chưa được hiệu chuẩn. Đây chính là 3 bài toán cốt lõi pha Học máy tập trung giải quyết.

## Slide 04: 5-fold StratifiedGroupKFold  *(Người trình bày: Đoàn Gia Bảo · ~0:55)*

Để đảm bảo tính trung thực khoa học tuyệt đối, nhóm thiết lập 5-fold StratifiedGroupKFold nhóm chặt theo patient_id trong nội bộ Folds 1 đến 8. Mẹo quan trọng là gán khóa phân tầng theo nhãn hiếm nhất của từng ca bệnh, nhờ đó bảng phía trên cho thấy ngay cả nhãn PMI chỉ 13 ca train vẫn chia rất đều 3-3-2-3-2, IPMI 5-5-5-6-5 và IPLMI 9-8-8-8-8. Đặc biệt, Test Fold 10 được khóa hoàn toàn trong suốt Phase 1 đến Phase 4.

## Slide 05: Phase 1 — Kỹ thuật đặc trưng  *(Người trình bày: Đoàn Gia Bảo · ~1:00)*

Ở Phase 1, dựa trên sinh lý điện tâm đồ, nhóm thiết kế thêm 162 đặc trưng hoàn toàn theo từng dòng dữ liệu nên không gây rò rỉ. Biểu đồ cho thấy tiến trình tăng rõ rệt từ F1 144 đặc trưng lên F3 782 đặc trưng, F5 946 đặc trưng, và đạt đỉnh ở F6 Top-300 chọn trong từng fold: Validation Macro-AP của LightGBM nhảy từ 0.521 lên 0.583, tăng hơn 6 điểm phần trăm dù giảm tới 68% số chiều. Ngay cả mô hình tuyến tính Logistic Regression cũng tăng VAL AP từ 0.470 lên 0.541.

## Slide 06: Phase 2 — 4 họ GBDT  *(Người trình bày: Đoàn Gia Bảo · ~0:55)*

Bước sang Phase 2, nhóm giữ cố định chính xác bộ Top-300 chọn trong từng fold để huấn luyện 4 họ GBDT hiện đại. Kết quả cực kỳ bổ trợ cho nhau: XGBoost mạnh nhất về OOF AP (0.4932), CatBoost mạnh nhất về khả năng phân tách (OOF AUROC 0.9402, Val AUROC 0.9510, chỉ mất 83.6 giây), còn LightGBM đạt F1 cao nhất (Val 0.5260). Một kinh nghiệm thực tế quý giá là chúng em phát hiện HGB dùng class_weight balanced trên nhãn siêu hiếm chậm tới 97 lần, nên đã chuẩn hóa spw_cap bằng 15 cho cả 4 mô hình.

## Slide 07: Phase 3A — Long-Tail Losses  *(Người trình bày: Hoàng Gia Huy · ~0:55)*

Chuyển sang phần học sâu dạng bảng của mình trình bày. Ở Phase 3A, nhóm xây dựng mạng Residual Tabular MLP với 2 khối residual, LayerNorm, SiLU và Dropout 0.3 để so sánh công bằng 3 hàm mất mát chuyên cho dữ liệu đuôi dài. Kết quả cho thấy Weighted BCE có giới hạn trọng số thắng rõ ở Macro-AP, đạt 0.4895 trên OOF và 0.5700 trên Val — vượt qua cả CatBoost đơn lẻ. Trong khi đó Focal Loss cho Brier tốt nhất còn Asymmetric Loss thiên về F1 nhưng làm méo xác suất mạnh hơn.

## Slide 08: Phase 3B — Tab-AMTL & Ablation  *(Người trình bày: Hoàng Gia Huy · ~1:05)*

Điểm nhấn kiến trúc của đồ án là mạng Tab-AMTL nhận thức giải phẫu tim. Encoder chia sẻ đặc trưng đồng thời dự đoán 9 nhãn MI chi tiết và 5 vùng giải phẫu lớn (Septal, Anterior, Lateral, Inferior, Posterior). Ràng buộc nhất quán MSE ép xác suất vùng lớn phải khớp với xác suất lớn nhất của các nhãn con thuộc vùng đó. Kết quả ablation ở đồ thị bên trái tăng đơn điệu tuyệt đối: mỗi thành phần loss thêm vào đều cải thiện đồng thời cả Val AP, Val AUROC và giảm mạnh OOF Brier từ 0.0727 xuống 0.0636.

## Slide 09: Phase 3C — Classifier Chain & Stacking  *(Người trình bày: Hoàng Gia Huy · ~1:00)*

Đột phá lớn nhất về hiệu năng đến từ việc mô hình hóa tường minh mối tương quan giữa 9 nhãn MI. Đầu tiên, Classifier Chain theo thứ tự giảm dần tần suất dùng inner 2-fold GroupKFold không rò rỉ đã đẩy LightGBM Val AP từ 0.5519 lên 0.5818. Tiếp theo, Multi-Label Stacking gom toàn bộ 54 xác suất OOF từ 6 mô hình đa dạng nhất vào không gian logit để meta-learner học ma trận tương quan chéo 9×9, đạt quán quân tuyệt đối trên cả OOF lẫn Val Fold 9 với Val AP chạm 0.5980.

## Slide 10: Phase 4 — Hiệu chuẩn & Khóa ngưỡng  *(Người trình bày: Hoàng Gia Huy · ~1:00)*

Trong y sinh, xác suất đáng tin cậy quan trọng không kém khả năng xếp hạng. Phase 4 cho thấy Platt Scaling cắt giảm sai số hiệu chuẩn ECE tới 78% cho CatBoost và 72.5% cho Tab-AMTL. Ngược lại, Isotonic Regression làm sụt AP ở toàn bộ 5 mô hình vì tạo các đoạn phẳng đồng hạng phá vỡ thứ hạng nhãn hiếm. Cuối cùng, nhóm chứng minh tune ngưỡng trực tiếp trên tập Val nhỏ 521 mẫu sẽ gây lạc quan giả, nên khóa hoàn toàn ngưỡng trên OOF 4,235 mẫu trước khi mở khóa Test Fold 10.

## Slide 11: Phase 6A — Kết quả cuối Test Fold 10  *(Người trình bày: Hoàng Gia Huy · ~1:10)*

Và đây là kết quả cuối cùng sau đúng một lần mở khóa Test Fold 10 độc lập, kiểm định bằng 2,000 lần Patient-Cluster Paired Bootstrap. So với Baseline XGBoost 144 đặc trưng: XGBoost_Cal đạt đỉnh Macro-AUROC 0.941 (p < 0.001) và AP 0.587 (p = 0.006). Quán quân tổng thể MultiLabel_Stacking đạt Macro-AP 0.596 (+0.082, p = 0.011), Macro-F1 0.547, Macro-Brier thấp nhất 0.0342 (p < 0.001) và Micro-AP phá mốc 0.907. Riêng kiến trúc TabAMTL_Full_Cal của nhóm vượt mọi GBDT đơn lẻ về Macro-F1 (0.530) và đứng số 1 toàn bảng về Micro-F1 (0.812).

## Slide 12: Bảng tổng hợp Test Fold 10  *(Người trình bày: Hoàng Gia Huy · ~0:45)*

Bảng tổng hợp đầy đủ cả 10 mô hình với khoảng tin cậy 95% theo cụm bệnh nhân. Điểm cộng rất trung thực khi phân tích bảng này là: tại sao MultiLabel_Stacking đứng đầu AP, F1, Brier, Micro-AP nhưng Macro-AUROC chỉ 0.912 so với 0.941 của XGBoost_Cal? Kiểm tra từng nhãn ở slide kế tiếp cho thấy nguyên nhân duy nhất nằm ở nhãn cực hiếm PMI chỉ có đúng 2 ca dương tính trên Test Fold 10.

## Slide 13: Phân tích từng nhãn đuôi dài  *(Người trình bày: Đoàn Gia Bảo · ~0:55)*

Bản đồ nhiệt theo từng nhãn cho thấy rõ câu chuyện phục hồi đuôi dài. IPMI vốn bị sụp F1 về 0 ở toàn bộ 4 baseline cũ nay đã đạt F1 0.333 với AUROC 0.989 dưới MultiLabel_Stacking. IPLMI dù vẫn khó nhưng AP tăng gần gấp 8 lần từ 0.023 lên 0.186. Các nhãn lớn tiếp tục cực kỳ vững vàng: ASMI bắt đúng 230 trên 234 ca, IMI bắt đúng 244 trên 267 ca, và ALMI vươn lên F1 0.691.

## Slide 14: Learning Curves & Error Analysis  *(Người trình bày: Đoàn Gia Bảo · ~0:55)*

Chuyển sang chẩn đoán sâu lỗi mô hình. Đường cong học bên trái chỉ ra hiện tượng variance cao với Train AP đạt 1.0 nhưng Val AP dừng quanh 0.56, khẳng định bài toán đang thiếu dữ liệu mẫu dương ở đuôi dài và giải thích chính xác vì sao regularization cùng Stacking giúp cải thiện rõ rệt. Bên phải, phân tích lỗi đối chiếu với độ chắc chắn nhãn scp_codes cho thấy phần lớn ca bỏ sót nằm ở nhóm bác sĩ chấm không chắc chắn dưới 50% — tới 100% ca FN của LMI và 75% ca FN của ASMI.

## Slide 15: SHAP toàn cục & đặc trưng ENG_*  *(Người trình bày: Hoàng Gia Huy · ~0:55)*

Để kiểm chứng mô hình học đúng sinh lý y khoa chứ không học mẹo, nhóm chạy phân tích SHAP toàn cục trên không gian Top-300. Kết quả vô cùng thuyết phục: 78 đặc trưng kỹ thuật giải phẫu ENG_* chỉ chiếm 26% số lượng biến nhưng đóng góp tới 28.01% tổng giá trị |SHAP|! Đặc biệt, ngay vị trí số 2 toàn cục là hiệu diện tích sóng Q giữa thành Dưới và thành Bên — đúng kinh điển cơ chế hình ảnh soi gương của nhồi máu cơ tim.

## Slide 16: Giới hạn & Hướng mở rộng AH-MTL  *(Người trình bày: Hoàng Gia Huy · ~0:50)*

Về mặt trung thực nghiên cứu, nhóm nêu rõ 3 giới hạn: số ca siêu hiếm trên Test rất nhỏ, nhãn dựa trên đồng thuận SCP-ECG trong phạm vi cohort MI, và dữ liệu sóng thô tạm hoãn do dung lượng ổ C hạn chế. Trong tương lai, thay vì tải 1.8 GB toàn bộ dataset, ta chỉ cần tải chọn lọc 5,288 bản ghi MI khoảng 450 MB để triển khai kiến trúc đa phương thức AH-MTL kết hợp ResNet1D và nhánh bảng 12SL+ENG, đồng thời kiểm định ngoài trên cohort độc lập.

## Slide 17: Kết luận & Q&A  *(Người trình bày: Đoàn Gia Bảo · ~0:40)*

Tóm lại, bằng quy trình chống rò rỉ chặt chẽ, 162 đặc trưng ECG giải phẫu, kiến trúc đa nhiệm Tab-AMTL, Cross-Label Stacking và hiệu chuẩn xác suất Platt, nhóm đã đạt bước tiến có ý nghĩa thống kê trên mọi chỉ số chính tại Test Fold 10 (AUROC 0.941, AP 0.596, F1 0.547, Brier 0.0342) và khôi phục thành công nhãn cực hiếm IPMI. Nhóm xin chân thành cảm ơn thầy/cô và các bạn đã lắng nghe và rất mong nhận được câu hỏi phản biện!


## PHỤ LỤC: CÂU HỎI PHẢN BIỆN & GỢI Ý TRẢ LỜI (Q&A DEFENSE)

**Q1: Tại sao `MultiLabel_Stacking` đạt Macro-AP (0.596) và Macro-F1 (0.547) cao nhất nhưng Macro-AUROC (0.912) lại thấp hơn `XGBoost_Cal` (0.941)?**
- **Trả lời:** Khi phân rã theo từng nhãn trên Test Fold 10, `MultiLabel_Stacking` thắng hoặc ngang bằng `XGBoost_Cal` trên 8/9 nhãn (`ALMI` 0.977, `ASMI` 0.971, `IMI` 0.959, `IPMI` 0.989, `AMI` 0.943, `LMI` 0.951). Chênh lệch Macro-AUROC duy nhất đến từ nhãn **`PMI`** chỉ có đúng **2 ca dương tính** trên Test (`0.734` vs `0.993`), làm kéo tụt trung bình macro khoảng `0.029`. Điều này nhấn mạnh sự cần thiết của báo cáo song song nhiều chỉ số (AP, Brier, ECE, Micro-AP) và khoảng tin cậy bootstrap trên dữ liệu đuôi dài.

**Q2: Có nguy cơ rò rỉ dữ liệu (data leakage) khi tạo `162` đặc trưng `ENG_*`, chọn `Top-300`, chạy `Classifier Chain` hay `Stacking` không?**
- **Trả lời:** Không. (1) `162` đặc trưng `ENG_*` tính hoàn toàn *row-wise* trên từng bản ghi độc lập (không dùng thống kê cột); (2) Chọn `Top-300`, Imputer, Scaler đều fit *bên trong từng fold train* của 5-fold `StratifiedGroupKFold` (`0` trùng `patient_id`); (3) `LGBM_ClassifierChain` dùng **inner 2-fold `GroupKFold`** để sinh xác suất trung gian chống rò rỉ; (4) `Stacking` và `Platt Scaling` chỉ học trên **OOF predictions** (Folds 1–8); (5) **Test Fold 10** được khóa kín đến Phase 6.

**Q3: Tại sao không tải sóng thô `records100/` để chạy `ResNet1D` ngay?**
- **Trả lời:** Vì ổ đĩa máy hiện chỉ còn `~8.6 GB` trống, trong khi trọn bộ `records100/` (~1.8 GB nén + giải nén) cộng PyTorch CUDA (~3 GB) sẽ đẩy máy vào rủi ro thiếu dung lượng. Hơn nữa với dữ liệu bảng `4,235 × 300`, các phương pháp GBDT + Tabular DL + Stacking chạy rất nhanh và mạnh. Hướng mở rộng tiếp theo là chỉ tải chọn lọc đúng `5,288` bản ghi MI (`~450 MB`) cho mô hình đa phương thức `AH-MTL`.

**Q4: Vì sao `Isotonic Regression` làm giảm mạnh AP ở cả 5 mô hình?**
- **Trả lời:** Isotonic Regression khớp một hàm đơn điệu bậc thang (piecewise constant). Trên các nhãn hiếm có ít mẫu dương, nhiều bản ghi bị gộp chung một giá trị xác suất (*ties*), phá vỡ thứ tự xếp hạng tinh tế ở vùng đầu Precision-Recall curve và làm sụt Macro-AP. Ngược lại, **Platt Scaling** là biến đổi sigmoid đơn điệu chặt (strictly monotonic) nên **giữ nguyên thứ hạng (AUROC/AP không đổi)** trong khi cắt giảm ECE tới `72–78%`.

**Q5: `Tab-AMTL` chứng minh giá trị của đầu ra giải phẫu như thế nào?**
- **Trả lời:** Trên cùng kiến trúc encoder và cùng loss `Weighted BCE`, thực nghiệm ablation cho thấy đường cong tăng đơn điệu trên Validation Fold 9: `L_MI` thuần (AP `0.5713`, AUROC `0.9292`, OOF Brier `0.0727`) → `+L_anat` (`0.5751`, `0.9306`, `0.0710`) → `+L_anat + L_cons` (`0.5773`, `0.9315`, `0.0636`). Trên Test Fold 10, `TabAMTL_Full_Cal` đạt Macro-F1 `0.530` (vượt mọi GBDT đơn lẻ) và Micro-F1 `0.812` (#1 toàn bảng).
