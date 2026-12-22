# Module LLM — Tầng Tổng hợp & Diễn giải Lâm sàng (`llm/`)

Module `llm/` đảm nhiệm vai trò sinh báo cáo và diễn giải kết quả suy luận bằng ngôn ngữ tự nhiên (tiếng Việt) trong hệ sinh thái **Thyroid-CDSS**.

---

## 1. Hai chế độ hoạt động (Dual-mode Architecture)

```
                       ┌───────────────────────────────┐
                       │   ThyroidExplainer (Facade)   │
                       └──────────────┬────────────────┘
                                      │
                   ┌──────────────────┴──────────────────┐
                   ▼                                     ▼
        ┌─────────────────────┐               ┌─────────────────────┐
        │  TemplateExplainer  │               │    OllamaClient     │
        │  (Chế độ 1 - 0 token│               │  (Chế độ 2 - LLM)   │
        │   chạy tức thì)     │               │  qwen2.5:3b local   │
        └──────────┬──────────┘               └──────────┬──────────┘
                   │                                     │
                   │                          [ResponseValidator]
                   │                        (Kiểm tra Nhãn & DOI)
                   │                                     │
                   └──────────────────┬──────────────────┘
                                      ▼
                             [ExplanationResult]
                             (Markdown + Struct)
```

1. **Chế độ 1 (`template`):**
   - Bộ tạo báo cáo tất định 100% (deterministic), **tiêu thụ 0 token**, hoạt động ngay mà không cần GPU hoặc LLM ngoại vi.
   - Trình bày 5 phần chuẩn hóa:
     1. Kết luận phân loại & Cơ chế suy luận C5.0.
     2. Bảng phân tích chỉ số xét nghiệm & khoảng tham chiếu sinh lý.
     3. Cảnh báo lâm sàng (Nghi ngờ suy giáp thứ phát `DEC-004`, thuộc tính bị thiếu, xung đột luật).
     4. Đối chiếu mô hình Machine Learning & SHAP.
     5. Bằng chứng y văn & Hướng dẫn thực hành từ kho RAG cục bộ.
     6. Tuyên bố từ chối trách nhiệm y tế bắt buộc.

2. **Chế độ 2 (`ollama`):**
   - Kết nối với mô hình ngôn ngữ lớn chạy cục bộ (mặc định `qwen2.5:3b`) qua HTTP REST API của Ollama (`http://localhost:11434/api/chat`).
   - Mức nhiệt độ `temperature = 0.1` nhằm giảm thiểu tối đa hiện tượng sáng tạo/bịa đặt trong y khoa.

3. **Chế độ tự động (`auto` - Mặc định):**
   - Kiểm tra kết nối tới Ollama:
     - Nếu Ollama đang chạy và phản hồi: Sử dụng LLM và chạy qua bộ kiểm định `ResponseValidator`. Nếu kết quả đạt chuẩn -> trả về; nếu phát hiện bịa đặt -> tự động chuyển chế độ an toàn sang `TemplateExplainer` (`generation_mode="template_fallback"`).
     - Nếu Ollama chưa bật: Tự động dùng `TemplateExplainer` tức thì mà không báo lỗi.

---

## 2. Bộ hậu kiểm an toàn y tế (`ResponseValidator`)

Mọi phản hồi được kiểm định nghiêm ngặt qua 4 tiêu chuẩn:
- **Tính nhất quán của nhãn (`label_consistency`):** Đảm bảo văn bản không tự ý thay đổi nhãn của hệ thống C5.0.
- **Không bịa đặt trích dẫn (`Zero DOI/URL Hallucination`):** Toàn bộ DOI (`10.xxxx/...`) và URL phải nằm trong danh mục bằng chứng được RAG Hybrid Search truy xuất thực tế.
- **Tính xác thực chỉ số xét nghiệm (`lab_value_grounding`):** Kiểm tra các con số nồng độ TSH, TT4, FTI đề cập có khớp với dữ liệu thực tế của bệnh nhân hoặc ngưỡng luật hay không.
- **Tuân thủ cảnh báo lâm sàng (`safety_checks`):** Khi có cờ `SUSPECT_SECONDARY_HYPOTHYROID`, văn bản bắt buộc phải có cảnh báo nghi ngờ tổn thương vùng tuyến yên/dưới đồi.

---

## 3. Cấu hình & Biến môi trường

Bạn có thể điều khiển chế độ hoạt động thông qua biến môi trường mà không cần sửa mã nguồn:

| Biến môi trường | Giá trị hỗ trợ | Mặc định | Ý nghĩa |
|---|---|---|---|
| `USE_OLLAMA` | `0` hoặc `1` | Không đặt | `0`: Ép dùng Template; `1`: Ép dùng Ollama |
| `LLM_MODE` | `template`, `ollama`, `auto` | `auto` | Lựa chọn chế độ sinh diễn giải |
| `OLLAMA_BASE_URL` | URL HTTP | `http://localhost:11434` | Địa chỉ máy chủ Ollama cục bộ |
| `LLM_MODEL` | Tên mô hình | `qwen2.5:3b` | Tên mô hình LLM trên Ollama |
| `LLM_TEMPERATURE` | Float | `0.1` | Nhiệt độ lấy mẫu (0.0 - 1.0) |

---

## 4. Hướng dẫn cài đặt Ollama (Tùy chọn)

Nếu bạn muốn kích hoạt Chế độ 2 với mô hình ngôn ngữ lớn `qwen2.5:3b`:

1. Tải và cài đặt Ollama từ trang chính thức: [https://ollama.com/download](https://ollama.com/download).
2. Mở Command Prompt / PowerShell và tải mô hình Qwen:
   ```bash
   ollama pull qwen2.5:3b
   ```
3. Khởi động dịch vụ Ollama (hoặc để ứng dụng chạy ngầm dưới khay hệ thống).
4. Hệ thống Thyroid-CDSS sẽ tự động nhận diện và chuyển sang sinh văn bản tự nhiên khi phát hiện dịch vụ hoạt động!

---

## 5. Chạy kiểm thử tự động

Tất cả unit test và integration test của module đều có thể chạy **100% offline**:

```bash
# Chạy toàn bộ test của module LLM
python -m unittest discover -s llm/tests -v

# Chạy kiểm thử tích hợp toàn bộ hệ thống (Rule Engine + RAG + LLM)
python -m unittest discover -s rule_based/tests -s rag/tests -s llm/tests -v
```
