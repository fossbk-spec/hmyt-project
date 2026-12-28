# Module RAG (`rag/`) — Kho Tri Thức & Truy Xuất Bằng Chứng

Module RAG xây dựng kho tri thức cục bộ 100% (`ChromaDB` + `all-MiniLM-L6-v2` + `langchain-text-splitters`) cho hệ thống **Thyroid-CDSS**, phục vụ truy xuất bằng chứng y khoa và tài liệu kỹ thuật có nguồn gốc rõ ràng.

## 1. Kiến trúc thành phần

- [`config.py`](config.py): Cấu hình tập trung (`RAGConfig`), không hardcode đường dẫn tuyệt đối.
  - `chunk_size=800`, `chunk_overlap=120` (theo ký tự): được chọn để phù hợp với giới hạn `max_seq_length = 256` wordpieces (~1000 ký tự) của `all-MiniLM-L6-v2`, tránh cắt cụt ngữ nghĩa.
- [`document_processor.py`](document_processor.py): `DocumentProcessor` đọc `.md`, `.json`, `.txt`, `.names`; chuyển đổi JSON thành văn bản có cấu trúc; trích xuất metadata (`related_classes`, `related_attributes`, `related_rule_ids`, `citations`); và sao chép bản sạch 6 tài liệu dự án vào `documents/project_docs/`.
- [`text_chunker.py`](text_chunker.py): `TextChunker` kết hợp `MarkdownHeaderTextSplitter` và `RecursiveCharacterTextSplitter`, bảo toàn header `section` và chuẩn hóa metadata sang kiểu nguyên thủy của ChromaDB (`str | int | float | bool`).
- [`embedding_manager.py`](embedding_manager.py): `EmbeddingManager` bọc `SentenceTransformer("all-MiniLM-L6-v2")` (384 chiều, lazy load, mặc định `local_files_only=True` chạy offline).
- [`vector_store.py`](vector_store.py): `VectorStore` bọc `chromadb.PersistentClient` với không gian cosine (`hnsw:space: cosine`).
- [`bm25_index.py`](bm25_index.py): `BM25Index` cài đặt Okapi BM25 thuần Python (`k1=1.5`, `b=0.75`) với tokenizer giữ nguyên số thập phân, DOI và ký hiệu gạch dưới.
- [`query_router.py`](query_router.py): `QueryRouter` tự động nhận diện `Rule N` và lớp đơn lẻ (`primary`/`compensated`/`secondary`) khi caller không truyền bộ lọc tường minh, đồng thời tránh khóa lớp khi so sánh $\ge 2$ lớp.
- [`retriever.py`](retriever.py): `Retriever` trả về `EvidenceChunk` (`chunk_id`, `content`, `score`, `metadata`, `citations`), hỗ trợ `search_mode="hybrid"|"semantic"|"bm25"` (hợp nhất RRF `k=60`), `auto_route=True`, lọc theo `rule_ids`, `predicted_class`, `category`, và mặc định loại bỏ mục `## References` (`include_references=False`).
- [`knowledge_base.py`](knowledge_base.py): `KnowledgeBase` điều phối toàn bộ pipeline và tích hợp chốt an toàn **STOP-2** (từ chối nạp `documents/fact_sheets/` nếu chưa có phê duyệt).

## 2. Hướng dẫn sử dụng nhanh

```python
from rag.knowledge_base import KnowledgeBase

kb = KnowledgeBase()
kb.ingest_project_docs()

results = kb.retrieve_evidence(
    query="Why did Rule 2 predict primary hypothyroid?",
    rule_ids=[2],
    predicted_class="primary",
    top_k=3,
)
for chunk in results:
    print(chunk.score, chunk.metadata["source_document"], chunk.citations)
```

## 3. Kiểm thử và Đánh giá Q1–Q6

```bash
.venv\Scripts\python.exe -m unittest discover -s rag/tests -v
.venv\Scripts\python.exe -m rag.evaluate_rag
```

Script `evaluate_rag.py` nạp idempotent `project_docs/` và 8 Fact Sheets (sau khi được phê duyệt tại STOP-2) vào `rag/chroma_db/`, chạy 6 kịch bản truy vấn Q1–Q6 (`rag_q1_q6_eval_results.json`) và benchmark đối chứng Semantic vs BM25 vs Hybrid trên 12 truy vấn (`rag2_hybrid_eval_results.json`).
