FAERS 2025 Q1–Q4 – nhóm tuổi 65–120 – Bộ dữ liệu phục vụ nghiên cứu Học máy trong Y tế

FILE ĐẦU RA
1. FAERS_2025_65plus_ML.csv: MỘT dòng mỗi caseid, gồm đặc trưng nhân khẩu học, số lượng thuốc, nhãn fall_reported.
2. FAERS_2025_65plus_medications.csv: MỘT dòng mỗi dòng thuốc được báo cáo (drug_seq, role, drugname, prod_ai, route, dose).
3. FAERS_2025_65plus_unique_drugs.csv: danh sách thuốc đã bỏ trùng theo tên trong từng caseid, chuẩn bị tra ACB và DDI.
4. FAERS_2025_65plus_fall_cases.csv: chỉ hồ sơ có PT đúng Fall.
5. FAERS_2025_65plus_indications.csv: chỉ định dùng thuốc; không được gọi là chẩn đoán/bệnh nền đã được xác minh.
6. FAERS_2025_summary.json: thống kê chất lượng và phương pháp.
7. FAERS_2025_tong_quan.xlsx: bảng tổng hợp + từ điển + mẫu 300 bản ghi.

CÁCH XỬ LÝ
- Gộp các báo cáo bốn quý 2025, lấy phiên bản CASEVERSION cao nhất trong từng CASEID, nếu trùng thì dùng FDA_DT mới hơn, sau đó quý sau hơn. Các caseid trong các file DELETE 2025 bị loại.
- Dựa vào AGE + AGE_COD chuyển đơn vị YR, MON, WK, DY, HR, DEC về số năm, chỉ lấy 65 đến 120 tuổi. Loại 30 tuổi báo cáo bất thường trên 120. AGE_GRP='E' mà thiếu tuổi số được loại theo tiêu chí đủ tuổi xác thực.
- Nối các bảng khác bằng PRIMARYID của phiên bản được chọn, không nối tùy tiện mọi quý bằng CASEID.
- fall_reported = 1 khi REAC có MedDRA preferred term bằng chính xác 'Fall'. 0 nếu KHÔNG có PT này trong báo cáo, KHÔNG có nghĩa người đó chắc chắn không bị té ngã.
- ACB và DDI KHÔNG tự gán. Các cột TO_COMPUTE để trống đến khi có thang ACB và danh mục DDI được kiểm chứng; thuốc mới chỉ thống nhất viết hoa/khoảng trắng, chưa mapping chuẩn tên hoạt chất hoàn toàn.
- Không dùng các trường AUDIT_ONLY hay phản ứng REAC, thời gian sau báo cáo làm đặc trưng dự đoán trước biến cố (rò rỉ nhãn). Thuốc và chỉ định trong FAERS cũng là thông tin được báo cáo SAU biến cố nên không chắc đáp ứng quan hệ thời gian của bài toán dự báo.

GIỚI HẠN KHOA HỌC QUAN TRỌNG
FAERS là cơ sở dữ liệu báo cáo nghi ngờ biến cố bất lợi, không phải một đoàn hệ theo dõi người có/không có té ngã. Những hồ sơ không đề cập Fall không phải chứng âm được xác minh. Vì vậy không thể coi độ chính xác/AUC khi học nhãn này là chất lượng dự đoán nguy cơ té ngã trong người cao tuổi nói chung; nếu tiếp tục chỉ nên gọi là mô hình nhận diện 'báo cáo có nhắc tới Fall' với kiểm định cẩn thận. Có sai lệch báo cáo, ghi thiếu, thay đổi phiên bản và thuốc ghi tên không chuẩn.

MỞ FILE
Các CSV dùng UTF-8 BOM, mở qua Excel > Data > From Text/CSV nếu Excel không tự tách cột. Bảng medications.csv vượt giới hạn 1.048.576 dòng mỗi sheet Excel: phân tích bằng Python/SQL hoặc chia nhiều sheet, không cắt bớt dữ liệu.
