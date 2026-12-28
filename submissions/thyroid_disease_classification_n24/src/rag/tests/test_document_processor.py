"""Unit tests cho `rag.document_processor.DocumentProcessor`."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rag.config import RAGConfig
from rag.document_processor import DocumentProcessor, ProcessedDocument


class TestDocumentProcessor(unittest.TestCase):
    """Kiểm tra đọc, chuẩn hóa văn bản và trích xuất metadata tài liệu RAG."""

    def setUp(self) -> None:
        self.processor = DocumentProcessor()
        self.config = RAGConfig()

    def test_process_c5_rules_json_specialized_format(self) -> None:
        rules_path = self.config.project_docs_dir / "c5_original_rules.json"
        doc = self.processor.process_file(rules_path, source_type="project_doc")
        self.assertIsInstance(doc, ProcessedDocument)
        self.assertEqual(doc.source_document, "c5_original_rules.json")
        self.assertEqual(doc.category, "rules")
        self.assertIn("## Rules", doc.content)
        self.assertIn("Rule 1: IF", doc.content)
        self.assertEqual(doc.related_rule_ids, list(range(1, 10)))
        self.assertIn("primary", doc.related_classes)
        self.assertIn("compensated", doc.related_classes)
        self.assertIn("negative", doc.related_classes)
        self.assertIn("TSH", doc.related_attributes)
        self.assertIn("FTI", doc.related_attributes)
        self.assertTrue(any("C5-Tutorial.html" in c for c in doc.citations))

    def test_process_generic_json_and_metadata_dict(self) -> None:
        mapping_path = self.config.project_docs_dir / "feature_mapping.json"
        doc = self.processor.process_file(mapping_path, source_type="project_doc")
        self.assertEqual(doc.category, "schema")
        self.assertIn("allhypo_columns:", doc.content)
        meta = doc.to_metadata_dict()
        self.assertEqual(meta["source_document"], "feature_mapping.json")
        self.assertIsInstance(meta["related_classes"], list)
        self.assertIsInstance(meta["citations"], list)

    def test_process_markdown_and_doi_extraction(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            md_path = Path(tmpdir) / "sample_guideline.md"
            md_path.write_text(
                "# Hypothyroidism\n\n"
                "Primary hypothyroidism shows elevated TSH and low FTI (Rule 2).\n"
                "See `https://www2.cs.uh.edu/~ceick/ai/C5-Tutorial.html#RULESETS` for details.\n"
                "Reference: Garber et al. (2012), doi: 10.4158/EP12280.GL and https://example.org/thyroid.\n",
                encoding="utf-8",
            )
            doc = self.processor.process_file(md_path, source_type="fact_sheet")
            self.assertEqual(doc.category, "clinical_guideline")
            self.assertEqual(doc.language, "en")
            self.assertIn("primary", doc.related_classes)
            self.assertIn("TSH", doc.related_attributes)
            self.assertIn("FTI", doc.related_attributes)
            self.assertEqual(doc.related_rule_ids, [2])
            self.assertIn("10.4158/EP12280.GL", doc.citations)
            self.assertIn("https://example.org/thyroid", doc.citations)
            self.assertIn("https://www2.cs.uh.edu/~ceick/ai/C5-Tutorial.html#RULESETS", doc.citations)
            self.assertFalse(any(c.endswith("`") for c in doc.citations))

            ref_fs_path = Path(tmpdir) / "thyroid_lab_reference_ranges.md"
            ref_fs_path.write_text("# Thyroid Lab Reference Ranges\n\nTSH 0.4-4.0 mIU/L.\n", encoding="utf-8")
            ref_fs_doc = self.processor.process_file(ref_fs_path, source_type="fact_sheet")
            self.assertEqual(ref_fs_doc.category, "clinical_guideline")

    def test_process_directory_project_docs_and_prepare(self) -> None:
        docs = self.processor.process_directory(self.config.project_docs_dir, source_type="project_doc")
        self.assertEqual(len(docs), 6)
        names = {d.source_document for d in docs}
        self.assertEqual(
            names,
            {
                "c5_original_rules.json",
                "feature_mapping.json",
                "README.md",
                "allhypo.names",
                "SOURCES.md",
                "decision_brief.md",
            },
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            copied = DocumentProcessor.prepare_project_docs(
                repo_root=self.config.project_root,
                target_dir=tmpdir,
            )
            self.assertEqual(len(copied), 6)
            for p in copied:
                self.assertTrue(p.exists())

    def test_error_handling_for_missing_or_unsupported_files(self) -> None:
        with self.assertRaises(FileNotFoundError):
            self.processor.process_file(Path("non_existent_file_12345.md"))
        with self.assertRaises(FileNotFoundError):
            self.processor.process_directory(Path("non_existent_dir_12345"))

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_file = Path(tmpdir) / "unsupported.pdf"
            bad_file.write_text("dummy", encoding="utf-8")
            with self.assertRaises(ValueError):
                self.processor.process_file(bad_file)


if __name__ == "__main__":
    unittest.main()
