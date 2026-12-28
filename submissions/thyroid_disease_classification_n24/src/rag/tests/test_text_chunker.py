"""Unit tests cho `rag.text_chunker.TextChunker` và chuẩn hóa metadata ChromaDB."""

from __future__ import annotations

import unittest

from rag.document_processor import ProcessedDocument
from rag.text_chunker import TextChunk, TextChunker, from_chroma_metadata, to_chroma_metadata


class TestTextChunker(unittest.TestCase):
    """Kiểm tra chia nhỏ văn bản, bảo toàn section và chuyển đổi metadata."""

    def test_invalid_chunker_parameters_raise(self) -> None:
        with self.assertRaises(ValueError):
            TextChunker(chunk_size=0, chunk_overlap=0)
        with self.assertRaises(ValueError):
            TextChunker(chunk_size=100, chunk_overlap=-1)
        with self.assertRaises(ValueError):
            TextChunker(chunk_size=100, chunk_overlap=100)

    def test_chroma_metadata_roundtrip(self) -> None:
        raw_meta = {
            "source_document": "doc.md",
            "chunk_index": 0,
            "score": 0.95,
            "active": True,
            "empty_field": None,
            "related_classes": ["primary", "compensated"],
            "related_attributes": ["TSH", "FTI"],
            "related_rule_ids": [1, 2],
            "citations": ["10.4158/EP12280.GL"],
        }
        chroma_meta = to_chroma_metadata(raw_meta)
        for val in chroma_meta.values():
            self.assertIsInstance(val, (str, int, float, bool))
        self.assertEqual(chroma_meta["empty_field"], "")

        restored = from_chroma_metadata(chroma_meta)
        self.assertEqual(restored["related_classes"], ["primary", "compensated"])
        self.assertEqual(restored["related_attributes"], ["TSH", "FTI"])
        self.assertEqual(restored["related_rule_ids"], [1, 2])
        self.assertEqual(restored["citations"], ["10.4158/EP12280.GL"])

        # Kiểm tra fallback dạng chuỗi phân tách dấu phẩy
        comma_meta = {"related_classes": "primary, negative"}
        self.assertEqual(from_chroma_metadata(comma_meta)["related_classes"], ["primary", "negative"])

    def test_markdown_header_preservation_and_chunk_size(self) -> None:
        long_para = "TSH measurement is critical for primary hypothyroidism diagnosis. " * 25
        md_content = (
            "# Thyroid Guidelines\n\n"
            "## Diagnostic Criteria\n\n"
            "### Primary Hypothyroidism\n\n"
            f"{long_para}\n\n"
            "## References\n\n"
            "Garber et al., 2012.\n"
        )
        doc = ProcessedDocument(
            source_document="test_guide.md",
            source_path="test_guide.md",
            source_type="fact_sheet",
            content=md_content,
            related_classes=["primary"],
            related_attributes=["TSH"],
            related_rule_ids=[1, 2],
        )
        chunker = TextChunker(chunk_size=400, chunk_overlap=50)
        chunks = chunker.chunk_document(doc)
        self.assertGreater(len(chunks), 2)
        for idx, chunk in enumerate(chunks):
            self.assertIsInstance(chunk, TextChunk)
            self.assertEqual(chunk.chunk_index, idx)
            self.assertEqual(chunk.chunk_id, f"fact_sheet__test_guide.md__chunk_{idx:04d}")
            self.assertLessEqual(len(chunk.content), 400)

        sections = [c.metadata["section"] for c in chunks]
        self.assertTrue(any("Thyroid Guidelines > Diagnostic Criteria > Primary Hypothyroidism" in s for s in sections))
        # References ngắn ("Garber et al., 2012." = 20 ký tự) giữ lại và gắn cờ is_reference_section=True
        ref_chunks = [c for c in chunks if c.metadata["is_reference_section"]]
        self.assertEqual(len(ref_chunks), 1)
        self.assertTrue(all(not c.metadata["is_reference_section"] for c in chunks if c not in ref_chunks))

    def test_header_only_chunks_dropped_and_chunk_level_metadata_isolated(self) -> None:
        md_content = (
            "# Primary Hypothyroidism\n\n"
            "## Empty Header Only\n\n"
            "## Definition\n\n"
            "Overt thyroid hormone deficiency with elevated serum thyrotropin levels.\n\n"
            "## Relationship to C5.0 Rules\n\n"
            "Rule 2 uses TSH > 6.0 and FTI <= 65.0 (doi: 10.4158/EP12280.GL).\n\n"
            "## References\n\n"
            "Garber et al., 2012, doi: 10.4158/EP12280.GL.\n"
        )
        doc = ProcessedDocument(
            source_document="primary_hypothyroidism.md",
            source_path="primary_hypothyroidism.md",
            source_type="fact_sheet",
            content=md_content,
        )
        chunker = TextChunker(chunk_size=800, chunk_overlap=120)
        chunks = chunker.chunk_document(doc)
        # Header-only "## Empty Header Only" phải bị loại bỏ và chỉ số chunk_index phải liên tục 0, 1, 2
        self.assertEqual(len(chunks), 3)
        self.assertEqual([c.chunk_index for c in chunks], [0, 1, 2])
        self.assertFalse(any("Empty Header Only" in c.metadata["section"] for c in chunks))

        # Chunk ở ## Definition không bị dính Rule 2 hay DOI ở mục khác, nhưng có fallback class 'primary'
        def_chunk = chunks[0]
        self.assertFalse(def_chunk.metadata["is_reference_section"])
        self.assertEqual(from_chroma_metadata(def_chunk.metadata)["related_rule_ids"], [])
        self.assertEqual(from_chroma_metadata(def_chunk.metadata)["citations"], [])
        self.assertEqual(from_chroma_metadata(def_chunk.metadata)["related_classes"], ["primary"])

        # Chunk ở ## Relationship to C5.0 Rules có Rule 2 và DOI riêng của nó
        rule_chunk = chunks[1]
        self.assertEqual(from_chroma_metadata(rule_chunk.metadata)["related_rule_ids"], [2])
        self.assertEqual(from_chroma_metadata(rule_chunk.metadata)["citations"], ["10.4158/EP12280.GL"])

        # Chunk ở ## References có is_reference_section=True
        self.assertTrue(chunks[2].metadata["is_reference_section"])

    def test_non_markdown_chunking(self) -> None:
        doc = ProcessedDocument(
            source_document="allhypo.names",
            source_path="allhypo.names",
            source_type="project_doc",
            content=("TSH: continuous.\n" * 60).strip(),
            section="General",
        )
        chunker = TextChunker(chunk_size=300, chunk_overlap=40)
        chunks = chunker.chunk_documents([doc])
        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0].metadata["section"], "General")
        self.assertTrue(chunks[0].chunk_id.startswith("project_doc__allhypo.names__chunk_"))

        # Kiểm tra nhánh non-Markdown cũng loại bỏ chunk chỉ có tiêu đề ngắn (< 20 ký tự body)
        short_json_doc = ProcessedDocument(
            source_document="feature_mapping.json",
            source_path="feature_mapping.json",
            source_type="project_doc",
            content="# feature_mapping.json\n\n" + ("allhypo_columns: TSH, TT4, FTI\n" * 15),
            section="General",
        )
        json_chunks = TextChunker(chunk_size=300, chunk_overlap=0).chunk_document(short_json_doc)
        self.assertFalse(any(c.content.strip() == "# feature_mapping.json" for c in json_chunks))


if __name__ == "__main__":
    unittest.main()
