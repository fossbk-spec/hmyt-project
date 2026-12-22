"""Unit tests cho `rag.vector_store.VectorStore` và `rag.retriever.Retriever`."""

from __future__ import annotations

import math
import tempfile
import unittest

from rag.retriever import EvidenceChunk, Retriever
from rag.text_chunker import to_chroma_metadata
from rag.vector_store import VectorStore


class _FakeEmbeddingManager:
    """Bộ tạo vector giả lập tất định (3 chiều) để unit test Retriever độc lập với model."""

    def encode_query(self, query: str, normalize: bool = True) -> list[float]:
        lower = query.lower()
        if "primary" in lower or "rule 1" in lower:
            vec = [1.0, 0.0, 0.0]
        elif "compensated" in lower:
            vec = [0.0, 1.0, 0.0]
        else:
            vec = [0.0, 0.0, 1.0]
        if normalize:
            norm = math.sqrt(sum(x * x for x in vec))
            return [x / norm for x in vec]
        return vec


class TestRetrieverAndVectorStore(unittest.TestCase):
    """Kiểm tra lưu trữ ChromaDB tạm thời, truy vấn cosine và lọc metadata."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.store = VectorStore(persist_dir=self._tmpdir.name, collection_name="test_rag")
        self.retriever = Retriever(
            vector_store=self.store,
            embedding_manager=_FakeEmbeddingManager(),  # type: ignore[arg-type]
            default_top_k=3,
        )

    def tearDown(self) -> None:
        self.retriever = None  # type: ignore[assignment]
        self.store = None  # type: ignore[assignment]
        self._tmpdir.cleanup()

    def _seed_sample_chunks(self) -> None:
        ids = ["c1", "c2", "c3", "c4_ref"]
        docs = [
            "Rule 1 predicts primary hypothyroid when TSH > 6 and TT4 <= 37.",
            "Rule 3 predicts compensated hypothyroid when TSH > 6 and FTI > 65.",
            "Allhypo dataset attribute reference for TSH and FTI.",
            "Garber JR et al. Clinical Practice Guidelines for Hypothyroidism. 2012.",
        ]
        vecs = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.95, 0.05, 0.0],
        ]
        metas = [
            to_chroma_metadata(
                {
                    "source_document": "c5_original_rules.json",
                    "category": "rules",
                    "is_reference_section": False,
                    "related_classes": ["primary"],
                    "related_rule_ids": [1],
                    "citations": ["https://www2.cs.uh.edu/~ceick/ai/C5-Tutorial.html"],
                }
            ),
            to_chroma_metadata(
                {
                    "source_document": "c5_original_rules.json",
                    "category": "rules",
                    "is_reference_section": False,
                    "related_classes": ["compensated"],
                    "related_rule_ids": [3],
                    "citations": ["https://www2.cs.uh.edu/~ceick/ai/C5-Tutorial.html"],
                }
            ),
            to_chroma_metadata(
                {
                    "source_document": "allhypo.names",
                    "category": "schema",
                    "is_reference_section": False,
                    "related_classes": ["negative"],
                    "related_rule_ids": [],
                    "citations": [],
                }
            ),
            to_chroma_metadata(
                {
                    "source_document": "primary_hypothyroidism.md",
                    "category": "clinical_guideline",
                    "is_reference_section": True,
                    "related_classes": ["primary"],
                    "related_rule_ids": [],
                    "citations": ["10.4158/EP12280.GL"],
                }
            ),
        ]
        count = self.store.upsert_chunks(ids=ids, documents=docs, embeddings=vecs, metadatas=metas)
        self.assertEqual(count, 4)

    def test_empty_store_and_invalid_top_k(self) -> None:
        self.assertEqual(self.store.count(), 0)
        self.assertEqual(self.retriever.retrieve("primary"), [])
        with self.assertRaises(ValueError):
            self.retriever.retrieve("primary", top_k=0)

    def test_retrieve_with_metadata_filters_and_delete_reset(self) -> None:
        self._seed_sample_chunks()
        self.assertEqual(self.store.count(), 4)

        # Mặc định include_references=False -> loại c4_ref
        hits = self.retriever.retrieve("primary rule 1", top_k=5)
        self.assertNotIn("c4_ref", [h.chunk_id for h in hits])
        self.assertIsInstance(hits[0], EvidenceChunk)
        self.assertEqual(hits[0].chunk_id, "c1")
        self.assertGreater(hits[0].score, 0.99)
        self.assertEqual(hits[0].citations, ["https://www2.cs.uh.edu/~ceick/ai/C5-Tutorial.html"])

        # Khi include_references=True (tắt auto_route để không suy luận rule_ids=[1]) -> c4_ref xuất hiện
        hits_with_ref = self.retriever.retrieve(
            "primary rule 1", top_k=5, include_references=True, auto_route=False
        )
        self.assertIn("c4_ref", [h.chunk_id for h in hits_with_ref])

        # Lọc theo rule_ids=[3] (tắt auto_route để test filter thô)
        hits_r3 = self.retriever.retrieve("primary", rule_ids=[3], top_k=5, auto_route=False)
        self.assertEqual([h.chunk_id for h in hits_r3], ["c2"])

        # Lọc theo predicted_class='compensated'
        hits_comp = self.retriever.retrieve("primary", predicted_class="compensated", top_k=5, auto_route=False)
        self.assertEqual([h.chunk_id for h in hits_comp], ["c2"])

        # Lọc theo category='schema'
        hits_schema = self.retriever.retrieve("primary", category="schema", top_k=5, auto_route=False)
        self.assertEqual([h.chunk_id for h in hits_schema], ["c3"])

        # Xóa 1 chunk và reset collection
        self.store.delete(ids=["c3"])
        self.assertEqual(self.store.count(), 3)
        self.store.reset()
        self.assertEqual(self.store.count(), 0)


if __name__ == "__main__":
    unittest.main()
