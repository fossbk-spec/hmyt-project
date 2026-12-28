"""Unit tests cho `rag.bm25_index.BM25Index` và Hybrid Search (RRF) trong `Retriever`."""

from __future__ import annotations

import math
import tempfile
import unittest

from rag.bm25_index import BM25Index, tokenize_medical_text
from rag.retriever import EvidenceChunk, Retriever
from rag.text_chunker import to_chroma_metadata
from rag.vector_store import VectorStore


class _FakeEmbeddingManager:
    """Embedding giả lập 3 chiều để unit test RRF fusion độc lập với model."""

    def encode_query(self, query: str, normalize: bool = True) -> list[float]:
        lower = query.lower()
        if "primary" in lower or "65.0" in lower:
            vec = [1.0, 0.0, 0.0]
        elif "compensated" in lower:
            vec = [0.0, 1.0, 0.0]
        else:
            vec = [0.0, 0.0, 1.0]
        if normalize:
            norm = math.sqrt(sum(x * x for x in vec))
            return [x / norm for x in vec]
        return vec


class TestBM25AndHybrid(unittest.TestCase):
    """Kiểm tra tokenizer y khoa, BM25 ranking, RRF fusion và lọc reference."""

    def test_medical_tokenizer_preserves_decimals_doi_and_identifiers(self) -> None:
        text = "Rule 4: TSH <= 22.0, T3 <= 2.3, FTI <= 65.0, SUSPECT_SECONDARY_HYPOTHYROID (10.1089/thy.2014.0028)."
        tokens = tokenize_medical_text(text)
        self.assertIn("22.0", tokens)
        self.assertIn("2.3", tokens)
        self.assertIn("65.0", tokens)
        self.assertIn("suspect_secondary_hypothyroid", tokens)
        self.assertIn("10.1089/thy.2014.0028", tokens)

    def test_bm25_ranking_and_reference_filtering(self) -> None:
        bm25 = BM25Index()
        bm25.build(
            [
                {
                    "chunk_id": "c1",
                    "content": "Rule 2 classifies primary hypothyroid when TSH > 6.0 and FTI <= 65.0.",
                    "metadata": to_chroma_metadata(
                        {
                            "category": "rules",
                            "is_reference_section": False,
                            "related_classes": ["primary"],
                            "related_rule_ids": [2],
                        }
                    ),
                },
                {
                    "chunk_id": "c2",
                    "content": "SUSPECT_SECONDARY_HYPOTHYROID alert when TSH <= 6.0 and TT4 <= 61.0.",
                    "metadata": to_chroma_metadata(
                        {
                            "category": "clinical_guideline",
                            "is_reference_section": False,
                            "related_classes": ["secondary"],
                            "related_rule_ids": [],
                        }
                    ),
                },
                {
                    "chunk_id": "c3_ref",
                    "content": "Jonklaas J et al. 10.1089/thy.2014.0028 FTI <= 65.0.",
                    "metadata": to_chroma_metadata(
                        {
                            "category": "clinical_guideline",
                            "is_reference_section": True,
                            "related_classes": ["primary"],
                            "related_rule_ids": [],
                        }
                    ),
                },
            ]
        )
        self.assertEqual(bm25.size, 3)

        hits = bm25.search("FTI <= 65.0", top_k=5, include_references=False)
        self.assertEqual([h["chunk_id"] for h in hits], ["c1"])
        self.assertGreater(hits[0]["score"], 0.0)

        hits_ref = bm25.search("10.1089/thy.2014.0028", top_k=5, include_references=True)
        self.assertEqual([h["chunk_id"] for h in hits_ref], ["c3_ref"])

    def test_hybrid_rrf_fusion_and_search_modes(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            store = VectorStore(persist_dir=tmpdir, collection_name="test_hybrid")
            chunks = [
                {
                    "chunk_id": "c_sem_and_kw",
                    "content": "Primary hypothyroid FTI <= 65.0 and TSH > 6.0.",
                    "metadata": to_chroma_metadata(
                        {
                            "category": "clinical_guideline",
                            "is_reference_section": False,
                            "related_classes": ["primary"],
                            "related_rule_ids": [2],
                            "citations": ["10.4158/EP12280.GL"],
                        }
                    ),
                },
                {
                    "chunk_id": "c_kw_only",
                    "content": "Exact threshold FTI <= 65.0 boundary note.",
                    "metadata": to_chroma_metadata(
                        {
                            "category": "clinical_guideline",
                            "is_reference_section": False,
                            "related_classes": ["primary"],
                            "related_rule_ids": [2],
                            "citations": [],
                        }
                    ),
                },
                {
                    "chunk_id": "c_ref",
                    "content": "References FTI <= 65.0 primary hypothyroid.",
                    "metadata": to_chroma_metadata(
                        {
                            "category": "clinical_guideline",
                            "is_reference_section": True,
                            "related_classes": ["primary"],
                            "related_rule_ids": [],
                            "citations": [],
                        }
                    ),
                },
            ]
            store.upsert_chunks(
                ids=[c["chunk_id"] for c in chunks],
                documents=[c["content"] for c in chunks],
                embeddings=[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.99, 0.01, 0.0]],
                metadatas=[c["metadata"] for c in chunks],
            )
            retriever = Retriever(
                vector_store=store,
                embedding_manager=_FakeEmbeddingManager(),  # type: ignore[arg-type]
                default_top_k=5,
            )

            hybrid_hits = retriever.retrieve(
                "primary FTI <= 65.0",
                search_mode="hybrid",
                include_references=False,
                top_k=5,
            )
            self.assertGreaterEqual(len(hybrid_hits), 2)
            self.assertIsInstance(hybrid_hits[0], EvidenceChunk)
            self.assertEqual(hybrid_hits[0].chunk_id, "c_sem_and_kw")
            self.assertTrue(0.0 < hybrid_hits[0].score <= 1.0)
            self.assertNotIn("c_ref", [h.chunk_id for h in hybrid_hits])

            with self.assertRaises(ValueError):
                retriever.retrieve("primary", search_mode="invalid")  # type: ignore[arg-type]

            retriever = None  # type: ignore[assignment]
            store = None  # type: ignore[assignment]


if __name__ == "__main__":
    unittest.main()
