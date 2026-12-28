# AGENTS.md — MODULE RULE-BASED SYSTEM

## 1. Phạm vi và chỉ dẫn chung

Đọc và tuân thủ AGENTS.md tại thư mục gốc của dự án trước khi thực hiện bất kỳ nhiệm vụ nào.

File này quy định riêng cho module rule_based/.

Không triển khai Machine Learning, XAI, RAG, LLM hoặc Web ngoài phạm vi nhiệm vụ được giao.

## 2. Mục tiêu nghiên cứu

Kiểm định khả năng tái sử dụng nguyên trạng 9 quy tắc C5.0 đã được công bố trên bộ dữ liệu Hypothyroid để áp dụng cho bộ dữ liệu Allhypo của dự án.

Sau khi được kiểm định và phê duyệt, bộ quy tắc sẽ được sử dụng làm bộ phân loại tham chiếu cho module kiểm tra tính nhất quán thống kê (Statistical Consistency Checking).

Nguồn quy tắc gốc:

https://www2.cs.uh.edu/~ceick/ai/C5-Tutorial.html#RULESETS

Nguồn tham khảo bổ sung:

- https://www.rulequest.com/see5-win.html
- https://www.rulequest.com/download.html
- https://www.rulequest.com/Install/install-unix.html
- https://archive.ics.uci.edu/dataset/102/thyroid+disease

## 3. Dữ liệu và tình trạng hiện tại

Dataset chính của dự án:

- allhypo.data
- allhypo.test
- allhypo.train
- allhypo.names, nếu có.

Phải xác minh sự tồn tại, chức năng thực tế và mối quan hệ giữa các file trên.

Dataset tham chiếu cần tìm kiếm:

- hypothyroid.data
- hypothyroid.test
- hypothyroid.names
- hypothyroid.rules, nếu có.

Dataset tham chiếu chỉ phục vụ việc xác minh và kiểm định khả năng chuyển giao bộ quy tắc, không thay thế Allhypo.

Hiện tại chưa có model .pkl, notebook EDA và notebook huấn luyện hoàn chỉnh.

Không coi các thành phần này là điều kiện bắt buộc để kiểm định dữ liệu và xây dựng Rule Base độc lập.

Không tự huấn luyện mô hình thay cho nhóm Machine Learning.

## 4. Bảo toàn bộ quy tắc gốc

- Trích xuất trực tiếp và chính xác 9 quy tắc từ tutorial.
- Giữ nguyên điều kiện logic, toán tử so sánh, ngưỡng phân loại, lớp dự đoán và confidence đã công bố.
- Không thêm, xóa hoặc chỉnh sửa quy tắc.
- Không huấn luyện lại C5.0.
- Không tự điều chỉnh các ngưỡng bằng dữ liệu Allhypo.
- Xác minh cơ chế bỏ phiếu, lớp mặc định, xử lý dữ liệu thiếu và hòa phiếu của See5.
- Chỉ thay đổi hình thức biểu diễn quy tắc để máy tính có thể thực thi.
- Nếu thông tin công bố không đủ để tái tạo chính xác hành vi phần mềm gốc, phải ghi nhận giới hạn.
- Không tuyên bố tương đương hoàn toàn với See5 khi chưa có bằng chứng.

## 5. Quy trình thực hiện

### Giai đoạn 1: Kiểm định dữ liệu

- Xác minh nguồn gốc và phiên bản của hai dataset.
- Điều tra cảnh báo lỗi dữ liệu Hypothyroid của UCI.
- Trích xuất và xác minh các thuộc tính cần thiết cho 9 quy tắc.
- So sánh cấu trúc, tên thuộc tính, kiểu dữ liệu và ý nghĩa thuộc tính.
- Xác minh đơn vị đo và thang đo.
- Kiểm tra cách tính FTI từ TT4 và T4U.
- Kiểm tra hệ thống nhãn bệnh.
- So sánh tỷ lệ và cơ chế biểu diễn dữ liệu thiếu.
- So sánh thống kê mô tả và phân bố theo từng lớp bệnh.
- So sánh phân bố tại các ngưỡng của 9 quy tắc.
- Kiểm tra sự trùng lặp giữa các tập huấn luyện và kiểm thử.
- Đánh giá nguy cơ Data Leakage.
- Đề xuất phương pháp chuyển đổi dữ liệu nếu cần.

Dừng để người nghiên cứu xác minh và phê duyệt trước khi xây dựng Rule Base.

### Giai đoạn 2: Xây dựng Rule Base

- Chuyển 9 quy tắc đã xác minh sang JSON.
- Lưu nguồn tham chiếu và phiên bản của bộ quy tắc.
- Xây dựng Data Adapter theo phương pháp được phê duyệt.
- Xây dựng Rule Engine.
- Xác định các quy tắc được kích hoạt trên từng bản ghi.
- Triển khai cơ chế bỏ phiếu, lớp mặc định và xử lý dữ liệu thiếu theo bằng chứng từ triển khai gốc.
- Xây dựng Unit Test và Boundary Test cho cả 9 quy tắc.

Dừng để người nghiên cứu kiểm tra mã nguồn và kết quả kiểm thử.

### Giai đoạn 3: Kiểm chứng và đánh giá

- Kiểm tra từng quy tắc với tài liệu gốc.
- Kiểm tra tính đúng đắn của Data Adapter.
- Kiểm tra giá trị biên, dữ liệu thiếu, hòa phiếu và nhiều quy tắc cùng kích hoạt.
- Tái lập kết quả của tutorial nếu có đủ dữ liệu và công cụ.
- So sánh dự đoán từng bản ghi với See5 gốc nếu khả thi.
- Đánh giá bộ quy tắc trên tập Allhypo đã được phê duyệt.
- Kiểm định độc lập và tính toán lại các kết quả quan trọng.

Dừng để người nghiên cứu nghiệm thu bộ quy tắc.

### Giai đoạn 4: Tích hợp hệ thống

Chỉ thực hiện khi Rule Base đã được nghiệm thu và mô hình Machine Learning đã sẵn sàng.

- Chạy Rule Engine song song với mô hình Machine Learning.
- Đối chiếu kết quả dự đoán.
- Đánh giá khả năng phát hiện lỗi của mô hình thông qua sự bất đồng.
- Xây dựng Statistical Consistency Checker.
- Kiểm thử tích hợp.

Không tự động thay thế dự đoán của Machine Learning bằng kết quả Rule Base.

## 6. Nguyên tắc chuyển đổi dữ liệu

- Chỉ chuyển đổi dữ liệu đầu vào, không thay đổi quy tắc gốc.
- Ánh xạ tên thuộc tính và kiểu dữ liệu dựa trên bằng chứng.
- Chỉ chuyển đổi đơn vị hoặc thang đo khi đã xác minh sự tương ứng.
- Kiểm tra sự khác biệt giữa FTI lưu sẵn và FTI tính từ công thức của tutorial.
- Không tự động sử dụng dữ liệu đã StandardScaler, log-transform hoặc imputation từ pipeline Machine Learning để thực thi các quy tắc gốc.
- Không tự suy đoán giá trị xét nghiệm bị thiếu.
- Không tự coi Negative là hoàn toàn khỏe mạnh.
- Mọi phép chuyển đổi phải được ghi nhận và phê duyệt.

## 7. Kiểm định sự trùng lặp và Data Leakage

- Không giả định hai dataset giống nhau chỉ vì có cùng nguồn gốc hoặc số lượng bản ghi.
- Chỉ sử dụng ID để đối chiếu sau khi xác minh hệ thống định danh.
- Đối chiếu chính xác bằng các thuộc tính chung đã được chuẩn hóa.
- Có thể sử dụng SHA-256 row fingerprint.
- Không đưa nhãn bệnh vào fingerprint chính.
- Phân tích riêng các trường hợp trùng thuộc tính nhưng khác nhãn.
- Phân biệt bản ghi khớp duy nhất, khớp nhiều đối tượng, nghi ngờ trùng và chưa tìm thấy đối tượng tương ứng.
- Đối chiếu gần đúng chỉ được thực hiện với ngưỡng sai số đã được phê duyệt.
- Không xem fingerprint giống nhau là bằng chứng tuyệt đối về danh tính bệnh nhân.
- Chỉ tạo danh sách đề xuất loại khỏi tập đánh giá, không xóa dữ liệu gốc.
- Không tuyên bố kiểm định độc lập nếu chưa giải quyết được nguy cơ overlap với dữ liệu tạo quy tắc.

## 8. Phương pháp đánh giá

Đánh giá từng quy tắc:

- Support.
- Coverage.
- Precision thực nghiệm.
- Sự khác biệt giữa confidence công bố và hiệu năng quan sát được.

Đánh giá toàn bộ Rule Base:

- Accuracy.
- Macro F1-score.
- Balanced Accuracy.
- Precision và Recall từng lớp.
- Confusion Matrix.
- Khoảng tin cậy phù hợp.
- Rule Coverage.
- Conflict Rate.
- Default Class Rate.

Khi mô hình Machine Learning sẵn sàng, bổ sung:

- Agreement Rate.
- Cohen's Kappa.
- ML Error Detection Recall.
- Alert Precision.
- False Alert Rate.
- Phân tích các trường hợp cả hai phương pháp cùng dự đoán sai.

Phải ghi rõ mẫu số, tập dữ liệu và chính sách xử lý các trường hợp không đủ bằng chứng.

Không sử dụng tập kiểm thử cuối cùng để lựa chọn hoặc điều chỉnh phương pháp.

## 9. Nguyên tắc diễn giải

Phân biệt:

- Kết quả phân loại của Rule Engine.
- Quy tắc được kích hoạt.
- Confidence của quy tắc.
- Kết quả kiểm tra tính nhất quán thống kê.
- Mức độ không chắc chắn.

Các trạng thái kiểm tra sau khi tích hợp:

- AGREEMENT: Hai bộ phân loại đồng thuận và có đủ cơ sở đối chiếu.
- DISAGREEMENT: Hai bộ phân loại bất đồng khi có đủ cơ sở đối chiếu.
- UNVERIFIED: Không đủ dữ liệu hoặc bằng chứng để kiểm tra.

Không coi dự đoán mặc định là bằng chứng xác nhận.

Không đánh đồng sự đồng thuận thống kê với tính đúng đắn lâm sàng.

## 10. Cấu trúc thư mục

Các sản phẩm kiểm định được lưu trong:

- rule_based/audit/raw/: Dataset tham chiếu.
- rule_based/audit/sources/: Nguồn dữ liệu và tài liệu.
- rule_based/audit/scripts/: Mã nguồn kiểm định.
- rule_based/audit/processed/: Dữ liệu phục vụ phân tích.
- rule_based/audit/reports/: Báo cáo và kết quả.
- rule_based/audit/tests/: Kiểm thử quá trình kiểm định.
- rule_based/audit/decisions/: Nhật ký phê duyệt.

Sau khi giai đoạn kiểm định được phê duyệt, có thể tạo:

- rule_based/c5_original_rules.json
- rule_based/feature_mapping.json
- rule_based/data_adapter.py
- rule_based/rule_engine.py
- rule_based/evaluate_rules.py
- rule_based/tests/
- rule_based/README.md

Chỉ tạo consistency_checker.py và các thành phần tích hợp khi được giao nhiệm vụ tương ứng.

Không thay đổi các file bên ngoài phạm vi module nếu chưa được phê duyệt.

## 11. Sản phẩm kiểm định bắt buộc

- source_manifest.csv
- dataset_comparison.csv
- feature_mapping.csv
- overlap_matrix.csv
- exact_matches.csv
- ambiguous_matches.csv
- exclusion_candidates.csv
- compatibility_report.md
- rule_implementation_report.md
- individual_rule_metrics.csv
- ruleset_metrics.csv
- independent_validation_report.md
- reproducibility_log.md
- human_decision_log.md

Các sản phẩm được tạo theo từng giai đoạn tương ứng, không tạo số liệu giả hoặc báo cáo kết quả khi chưa thực hiện.

## 12. Tiêu chuẩn nghiệm thu và giám sát

- Lập Implementation Plan trước mỗi giai đoạn.
- Yêu cầu phê duyệt dataset tham chiếu, phương pháp chuyển đổi và tiêu chí đối chiếu.
- Mọi kết quả phải có bằng chứng và khả năng tái lập.
- Phân loại từng tiêu chí theo PASS, FAIL hoặc INCONCLUSIVE.
- Khi không thể xác minh thông tin quan trọng, phải báo cáo giới hạn và đề xuất phương án tiếp theo.
- Không tự ý chuyển sang giai đoạn tiếp theo.
- Không tự ý kết luận rằng bộ quy tắc phù hợp với Allhypo.
- Quyết định tái sử dụng và tích hợp bộ quy tắc thuộc về người nghiên cứu.

Toàn bộ kế hoạch, báo cáo và nội dung trao đổi phải bằng tiếng Việt.