"""Integration tests cho `rag.knowledge_base.KnowledgeBase` trên `project_docs/` với ChromaDB tạm."""

from __future__ import annotations

import tempfile
import unittest

from rag.config import RAGConfig
from rag.knowledge_base import KnowledgeBase
from rag.retriever import EvidenceChunk


class TestKnowledgeBaseIntegration(unittest.TestCase):
    """Kiểm thử end-to-end nạp 6 tài liệu dự án và truy xuất bằng chứng (không chạm rag/chroma_db/)."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.config = RAGConfig(chroma_persist_dir=self._tmpdir.name, collection_name="test_thyroid_rag")
        self.kb = KnowledgeBase(config=self.config)

    def tearDown(self) -> None:
        self.kb = None  # type: ignore[assignment]
        self._tmpdir.cleanup()

    def test_stop2_guard_blocks_unapproved_fact_sheets(self) -> None:
        with self.assertRaises(PermissionError):
            self.kb.ingest_directory(self.config.fact_sheets_dir, source_type="fact_sheet")

    def test_ingest_project_docs_and_retrieve_evidence(self) -> None:
        inserted = self.kb.ingest_project_docs(prepare_if_missing=False)
        self.assertGreater(inserted, 10)
        self.assertEqual(self.kb.count(), inserted)

        # Truy xuất bằng chứng cho Rule 1 (primary hypothyroid)
        res_r1 = self.kb.retrieve_evidence(
            query="Rule 1 primary hypothyroid TSH > 6.0 and TT4 <= 37.0",
            rule_ids=[1],
            predicted_class="primary",
            top_k=3,
        )
        self.assertGreater(len(res_r1), 0)
        self.assertIsInstance(res_r1[0], EvidenceChunk)
        self.assertGreaterEqual(res_r1[0].score, 0.0)
        self.assertLessEqual(res_r1[0].score, 1.0)
        self.assertIn(1, res_r1[0].metadata["related_rule_ids"])

        # Truy xuất tài liệu nguồn tham khảo (category='reference')
        res_ref = self.kb.retrieve_evidence(
            query="UCI Thyroid Disease Dataset Ross Quinlan See5 tutorial",
            category="reference",
            top_k=3,
        )
        self.assertGreater(len(res_ref), 0)
        self.assertTrue(any("SOURCES.md" == c.metadata["source_document"] for c in res_ref))

        # Reset collection tạm
        self.kb.reset()
        self.assertEqual(self.kb.count(), 0)

    def test_ingest_fact_sheets_and_q1_to_q6_scenarios(self) -> None:
        n_proj = self.kb.ingest_project_docs(prepare_if_missing=False)
        n_fs = self.kb.ingest_directory(
            self.config.fact_sheets_dir,
            source_type="fact_sheet",
            allow_unapproved_fact_sheets=True,
        )
        self.assertGreater(n_proj, 10)
        self.assertGreater(n_fs, 50)
        self.assertEqual(self.kb.count(), n_proj + n_fs)

        # Q1: Giải thích rule prediction
        q1 = self.kb.retrieve_evidence(
            query="Why are TSH > 6.0 and FTI <= 65.0 classified as primary hypothyroid?",
            rule_ids=[1, 2],
            predicted_class="primary",
            top_k=5,
        )
        self.assertGreater(len(q1), 0)
        self.assertTrue(all("primary" in c.metadata["related_classes"] for c in q1))

        # Q2: Giải thích disagreement ML vs Rule
        q2 = self.kb.retrieve_evidence(
            query="How to interpret disagreement between compensated hypothyroidism and negative classification near TSH and FTI thresholds?",
            rule_ids=[3, 4],
            top_k=5,
        )
        self.assertGreater(len(q2), 0)
        self.assertTrue(all(any(r in c.metadata["related_rule_ids"] for r in (3, 4)) for c in q2))

        # Q3: Tra cứu giá trị tham chiếu xét nghiệm (FS-04 phải có category='clinical_guideline')
        q3 = self.kb.retrieve_evidence(
            query="What are the normal reference ranges and SI unit conversions for TSH, TT4, T3, T4U, and FTI?",
            category="clinical_guideline",
            top_k=5,
        )
        self.assertGreater(len(q3), 0)
        self.assertTrue(all(c.metadata["category"] == "clinical_guideline" for c in q3))
        self.assertTrue(any(c.metadata["source_document"] == "thyroid_lab_reference_ranges.md" for c in q3))

        # Q4: Tra cứu bệnh lý tuyến giáp
        q4 = self.kb.retrieve_evidence(
            query="Definition, pathophysiology, and diagnostic criteria of compensated subclinical hypothyroidism",
            predicted_class="compensated",
            top_k=5,
        )
        self.assertGreater(len(q4), 0)
        self.assertTrue(all("compensated" in c.metadata["related_classes"] for c in q4))

        # Q5: Giải thích cảnh báo lâm sàng
        q5 = self.kb.retrieve_evidence(
            query="What is SUSPECT_SECONDARY_HYPOTHYROID and how does secondary hypothyroidism differ from primary?",
            top_k=5,
        )
        self.assertGreater(len(q5), 0)
        self.assertTrue(any("secondary" in c.metadata["source_document"] for c in q5))

        # Q6: Giải thích thuật toán C5.0
        q6 = self.kb.retrieve_evidence(
            query="How does C5.0 unordered ruleset weighted voting, Laplace confidence, and default class fallback work?",
            top_k=5,
        )
        self.assertGreater(len(q6), 0)
        self.assertTrue(any("c5_" in c.metadata["source_document"] for c in q6))

        # Xác nhận không có header-only chunk và không có mục References trong top-5 Q1..Q6
        for q_res in (q1, q2, q3, q4, q5, q6):
            for c in q_res:
                self.assertFalse(c.metadata.get("is_reference_section", False))
                self.assertGreaterEqual(len(c.content.strip()), 20)
                self.assertFalse(any(url.endswith("`") for url in c.citations))

        # Xác nhận có thể lấy lại mục References khi bật include_references=True
        q4_with_ref = self.kb.retrieve_evidence(
            query="Garber clinical practice guidelines hypothyroidism references",
            predicted_class="compensated",
            top_k=10,
            include_references=True,
        )
        self.assertTrue(any(c.metadata.get("is_reference_section", False) for c in q4_with_ref))

        # Kiểm chứng hybrid search offline và auto_route
        q_hybrid = self.kb.retrieve_evidence(
            query="Rule 2 FTI <= 65.0 primary hypothyroid",
            search_mode="hybrid",
            auto_route=True,
            top_k=5,
        )
        self.assertGreater(len(q_hybrid), 0)
        self.assertTrue(all(2 in c.metadata["related_rule_ids"] for c in q_hybrid))


if __name__ == "__main__":
    unittest.main()
