# AGENTS.md — MODULE RAG (RETRIEVAL-AUGMENTED GENERATION)

## 1. Phạm vi và chỉ dẫn chung

Đọc và tuân thủ `AGENTS.md` tại thư mục gốc của dự án trước khi thực hiện bất kỳ nhiệm vụ nào.

File này quy định riêng cho module `rag/`.

Không triển khai Machine Learning, XAI, Rule-based System, LLM, Backend hoặc Frontend ngoài phạm vi nhiệm vụ được giao. Không sửa đổi dữ liệu gốc (`data/allhypo.*`) hoặc các module đã nghiệm thu (`rule_based/`).

## 2. Mục tiêu module

Xây dựng kho tri thức cục bộ (`ChromaDB` + `all-MiniLM-L6-v2` + `langchain-text-splitters`) phục vụ truy xuất bằng chứng y khoa và tài liệu kỹ thuật có nguồn gốc rõ ràng, hỗ trợ module LLM diễn giải kết quả phân loại của Rule-Based System và Machine Learning.

RAG **chỉ truy xuất tài liệu và bằng chứng**, không tự sinh kết luận chẩn đoán, không sửa đổi nhãn dự đoán của ML hoặc Rule Engine.

## 3. Quyết định thiết kế đã phê duyệt (`rag_implementation_plan.md`)

- **DEC-RAG-001:** Không có PDF guideline sẵn → sử dụng **Fact Sheets** tiếng Anh do agent biên soạn kèm trích dẫn đầy đủ.
- **DEC-RAG-002:** Mọi DOI/ISBN trích dẫn trong Fact Sheet phải được Agent Verifier kiểm chứng độc lập (tồn tại trên `doi.org`/Crossref, khớp tác giả/tiêu đề/năm, cross-check giá trị tham chiếu).
- **DEC-RAG-003:** Quy trình kiểm chứng 3 lớp: Writer biên soạn → Verifier phản biện & kiểm DOI → Người nghiên cứu nghiệm thu (PASS/FAIL) trước khi nạp vào ChromaDB.
- **DEC-RAG-004:** Phạm vi kho tri thức chỉ bao gồm **hypothyroidism** (`primary`, `compensated`, `secondary` cho cảnh báo, `negative`/khoảng tham chiếu bình thường), không mở rộng sang hyperthyroidism.
- **DEC-RAG-005:** Embedding model mặc định là `all-MiniLM-L6-v2` (384 chiều, local, offline sau khi tải 1 lần).
- **DEC-RAG-006:** Pipeline 100% local (`ChromaDB` persistent + `sentence-transformers` + `langchain-text-splitters`), không gửi dữ liệu dự án ra API bên ngoài.
- **DEC-RAG-007:** Môi trường cài đặt cô lập trong `.venv/` của dự án.
- **DEC-RAG-008:** Ngôn ngữ Fact Sheet và nội dung kho tri thức là **tiếng Anh**; toàn bộ báo cáo, kế hoạch, nhật ký kiểm chứng và trao đổi với người nghiên cứu bằng **tiếng Việt**.

## 4. Nguyên tắc liêm chính khoa học cho Fact Sheets

- **Mỗi tuyên bố khoa học (factual claim) bắt buộc có trích dẫn nguồn gốc** (tác giả, năm, tên tài liệu/tạp chí, section/table, DOI hoặc ISBN/URL chính thức). Không có nguồn xác minh → không được đưa vào Fact Sheet.
- Nghiêm cấm bịa đặt DOI, ISBN, tác giả, số trang, hoặc khoảng tham chiếu xét nghiệm.
- Phân biệt rõ:
  - Bằng chứng từ guideline/tài liệu y khoa (ATA, AACE, ETA, Harrison's, Williams,...).
  - Ngưỡng định lượng đặc thù của bộ quy tắc C5.0 / tập dữ liệu Garvan (`allhypo`), đặc biệt lưu ý đơn vị đo trong tập `allhypo` (ví dụ `TT4` trong Allhypo có thể khác đơn vị chuẩn hiện đại nếu là nmol/L vs µg/dL — cần đối chiếu thực nghiệm hoặc ghi rõ phạm vi dữ liệu gốc khi chưa xác minh đơn vị chính thức của Garvan 1987).
- Không chứa dữ liệu cá nhân hoặc nhãn từng bản ghi bệnh nhân từ `allhypo` trong Fact Sheet.
- **Tuyệt đối không nạp Fact Sheet chưa đạt PASS từ người nghiên cứu (STOP-2) vào ChromaDB chính thức.**

## 5. Cấu trúc thư mục quy chuẩn

```
rag/
├── AGENTS.md
├── __init__.py
├── config.py
├── document_processor.py
├── text_chunker.py
├── embedding_manager.py
├── vector_store.py
├── retriever.py
├── knowledge_base.py
├── README.md
├── requirements.txt
├── documents/
│   ├── fact_sheets/
│   ├── project_docs/
│   └── verification_reports/
├── chroma_db/
└── tests/
```

## 6. Điểm dừng phê duyệt (Human-in-the-loop)

- **STOP-1:** Phê duyệt Implementation Plan (`rag_implementation_plan.md`) — ĐÃ PHÊ DUYỆT.
- **STOP-2:** Trình 8 Fact Sheets + Báo cáo kiểm chứng DOI/y khoa của Verifier để người nghiên cứu đánh giá PASS/FAIL trước khi nạp Fact Sheets vào ChromaDB.
- **STOP-3:** Nghiệm thu RAG-1 sau khi Integration Test Q1–Q6 hoàn tất.
