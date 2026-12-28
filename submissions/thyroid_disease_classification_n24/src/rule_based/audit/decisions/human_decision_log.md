# NHẬT KÝ QUYẾT ĐỊNH CỦA NGƯỜI NGHIÊN CỨU (HUMAN DECISION LOG)

**Dự án:** Thyroid-CDSS  
**Module:** `rule_based/audit`  
**Vai trò phụ trách:** Agent 01 — Biomedical Data Researcher & Reproducibility Specialist  

---

## Danh mục Quyết định đã thông qua

### Quyết định DEC-001: Phê duyệt Implementation Plan
- **Thời điểm:** 2026-11-25 17:02:59
- **Người phê duyệt:** Người nghiên cứu (Human Researcher)
- **Tài liệu căn cứ:** `implementation_plan.md` (PLAN-RULE-AUDIT-01)
- **Nội dung:** Cho phép Agent 01 thực hiện toàn bộ 6 gói nhiệm vụ kiểm định dữ liệu trong Giai đoạn 1 (Data Audit) theo cấu trúc thư mục và danh mục sản phẩm quy chuẩn. Giữ nguyên điểm dừng phê duyệt trước khi chuyển sang Giai đoạn 2 hoặc module khác.

### Quyết định DEC-002: Lựa chọn nguồn tải và đối soát dataset tham chiếu
- **Thời điểm:** 2026-11-25 17:04:30
- **Trạng thái:** Đã thực thi
- **Nội dung:** Tải bộ dữ liệu `hypothyroid.data` (3.163 bản ghi, 2 lớp gốc) từ UCI Machine Learning Repository vào `rule_based/audit/raw/` để đối chiếu với cảnh báo lịch sử "questionable integrity". Đồng thời ghi nhận rằng bộ quy tắc trong See5 Tutorial thực tế được huấn luyện trên cấu trúc dẫn xuất từ Allhypo (3 lớp: primary, compensated, negative, có công thức $FTI := TT4 / T4U$).

### Quyết định DEC-003: Xử lý lớp `secondary hypothyroid`
- **Thời điểm:** 2026-11-25 17:04:30
- **Căn cứ:** AGENTS.md Mục 1 quy định bài toán gồm 3 lớp (`negative`, `primary hypothyroid`, `compensated hypothyroid`). Lớp `secondary hypothyroid` nằm ngoài phạm vi phân loại hiện tại.
- **Quyết định phương pháp:** Trong quá trình đánh giá độ bao phủ và hiệu năng sơ bộ của 9 quy tắc, 2 bản ghi `secondary hypothyroid` trong tập train sẽ được theo dõi riêng biệt (như các ca bệnh ngoài phạm vi - out-of-scope) và không tính vào mẫu số của các metric 3 lớp chính thức.

### Quyết định DEC-004: Phê duyệt Kết quả Kiểm định Giai đoạn 1 và Mở khóa Triển khai Giai đoạn 2
- **Thời điểm:** 2026-11-25 17:48:12
- **Người phê duyệt:** Người nghiên cứu (Human Researcher)
- **Tài liệu căn cứ:** `rule_based/orchestration/decision_brief.md`, `rule_based/orchestration/verification_matrix.csv`, `rule_based/audit/reports/data_audit_verification.md`
- **Nội dung phê duyệt (Đồng ý toàn bộ 5 quyết định):**
  1. **Chế độ FTI:** Phê duyệt sử dụng mặc định $FTI := TT4 / T4U$ khi có đủ $TT4$ và $T4U > 0$, tự động fallback về $FTI$ ghi sẵn cho 4 bản ghi thiếu một trong hai chỉ số.
  2. **Cập nhật SHA-256:** Cho phép cập nhật 3 mã SHA-256 thực tế của `allhypo.data`, `allhypo.test`, `allhypo.names` vào `source_manifest.csv` và đính kèm bảng hiệu đính vào các báo cáo cũ.
  3. **Chính sách đánh giá Holdout:** Đánh giá song song trên toàn bộ Allhypo Test (972 ca) và tập kiểm thử sạch độc lập (864 ca sạch sau khi loại trừ 108 ca overlap/leakage).
  4. **Cảnh báo lâm sàng:** Thêm cờ cảnh báo `clinical_alert: "SUSPECT_SECONDARY_HYPOTHYROID"` trong `RuleEngine` khi $TSH \le 6.0$ kèm $TT4 \le 61.0$ hoặc $FTI \le 65.0$.
  5. **Mở khóa Giai đoạn 2:** Cho phép Swarm chính thức triển khai xây dựng `rule_based/c5_original_rules.json`, `rule_based/feature_mapping.json`, `rule_based/data_adapter.py`, `rule_based/rule_engine.py`, `rule_based/evaluate_rules.py`, `rule_based/README.md` và bộ kiểm thử `rule_based/tests/`.
