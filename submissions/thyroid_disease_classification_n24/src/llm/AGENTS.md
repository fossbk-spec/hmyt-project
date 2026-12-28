# AGENTS.md — QUY ĐỊNH MODULE LLM (`llm/`)

## 1. Mục tiêu và Phạm vi
Module `llm/` đảm nhiệm vai trò tầng tổng hợp và diễn giải bằng ngôn ngữ tự nhiên (tiếng Việt) trong hệ thống hỗ trợ quyết định lâm sàng Thyroid-CDSS.
Module cung cấp hai chế độ:
- **Chế độ 1 (`template`):** Bộ sinh diễn giải tất định (deterministic), không dùng mô hình ngoài, tiêu thụ 0 token, hoạt động tức thì.
- **Chế độ 2 (`ollama`):** Kết nối LLM cục bộ (mặc định `qwen2.5:3b`) qua Ollama HTTP API (chạy tại máy cục bộ).
- **Chế độ tự động (`auto`):** Ưu tiên kết nối Ollama nếu sẵn sàng; tự động fallback sang Template nếu Ollama không hoạt động hoặc đầu ra vi phạm kiểm định.

## 2. Nguyên tắc Liêm chính AI Y tế (`AGENTS.md` §7)
1. **Không can thiệp nhãn phân loại:**
   - LLM KHÔNG ĐƯỢC PHÉP thay đổi nhãn phân loại do Rule Engine hoặc Machine Learning đưa ra.
   - Nhãn dự đoán hiển thị luôn giữ nguyên từ kết quả suy luận định lượng.
2. **Phân tách 3 lớp thông tin minh bạch:**
   - *(1) Kết quả phân loại định lượng:* Lớp dự đoán, quy tắc kích hoạt, độ tin cậy từ C5.0 Rule Engine (hoặc ML khi tích hợp).
   - *(2) Bằng chứng y khoa trích xuất:* Trích đoạn tài liệu từ kho RAG cục bộ, gắn kèm nguồn và DOI có thật.
   - *(3) Lời diễn giải tổng hợp:* Lời giải thích tự nhiên, liên kết triệu chứng của bệnh nhân với tiêu chuẩn y khoa.
3. **Cấm bịa đặt (Zero Hallucination Tolerance):**
   - Không được bịa đặt chỉ số xét nghiệm của bệnh nhân ngoài các giá trị thực tế đã cung cấp (TSH, TT4, T3, T4U, FTI, v.v.).
   - Không được bịa đặt tài liệu tham khảo, bài báo hoặc mã định danh DOI không có trong danh sách RAG trả về (`allowed_citations`).
4. **Cảnh báo an toàn và thể hiện sự không chắc chắn:**
   - Khi có cảnh báo lâm sàng phụ trợ `SUSPECT_SECONDARY_HYPOTHYROID` (TSH không tăng nhưng FT4/FTI thấp nghi suy giáp thứ phát), bắt buộc hiển thị cảnh báo nổi bật.
   - Khi không có quy tắc nào khớp (`is_default=True` / `DEFAULT_FALLBACK`) hoặc có xung đột luật (`has_conflict=True`), phải nêu rõ sự không chắc chắn.
   - Mọi kết quả diễn giải phải đi kèm tuyên bố từ chối trách nhiệm lâm sàng: *Hệ thống phục vụ nghiên cứu và học tập, chưa được xác nhận để sử dụng lâm sàng.*
5. **Hậu kiểm bắt buộc (`ResponseValidator`):**
   - Mọi phản hồi trước khi trả về người dùng phải qua bộ lọc kiểm tra nhãn, chỉ số xét nghiệm và trích dẫn. Nếu phát hiện vi phạm, hệ thống tự động fallback về bản mẫu an toàn `TemplateExplainer`.
