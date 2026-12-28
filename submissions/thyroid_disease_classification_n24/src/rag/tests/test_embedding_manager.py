"""Unit tests cho `rag.embedding_manager.EmbeddingManager`."""

from __future__ import annotations

import math
import os
import unittest

from rag.embedding_manager import EmbeddingManager


class TestEmbeddingManager(unittest.TestCase):
    """Kiểm tra lazy loading, số chiều 384 và chuẩn hóa vector của all-MiniLM-L6-v2."""

    def test_lazy_load_and_empty_inputs(self) -> None:
        manager = EmbeddingManager(model_name="all-MiniLM-L6-v2", expected_dimension=384)
        self.assertFalse(manager.is_loaded)
        self.assertEqual(manager.dimension, 384)
        self.assertEqual(manager.encode_documents([]), [])
        self.assertFalse(manager.is_loaded)

        with self.assertRaises(ValueError):
            manager.encode_query("")
        with self.assertRaises(ValueError):
            manager.encode_query("   ")

    def test_encode_documents_and_query_semantics(self) -> None:
        prev_hf = os.environ.get("HF_HUB_OFFLINE")
        prev_tf = os.environ.get("TRANSFORMERS_OFFLINE")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        try:
            manager = EmbeddingManager(
                model_name="all-MiniLM-L6-v2",
                expected_dimension=384,
                local_files_only=True,
            )
            self.assertTrue(manager.local_files_only)
            docs = [
                "Primary hypothyroidism is characterized by elevated TSH and low FT4 or FTI.",
                "Sunny weather with mild temperatures is expected tomorrow afternoon.",
            ]
            doc_vecs = manager.encode_documents(docs, normalize=True)
            self.assertTrue(manager.is_loaded)
            self.assertEqual(manager.dimension, 384)
            self.assertEqual(len(doc_vecs), 2)
            for vec in doc_vecs:
                self.assertEqual(len(vec), 384)
                norm = math.sqrt(sum(x * x for x in vec))
                self.assertAlmostEqual(norm, 1.0, places=4)

            q_vec = manager.encode_query("High TSH and low FTI in hypothyroidism", normalize=True)
            self.assertEqual(len(q_vec), 384)

            sim_thyroid = sum(a * b for a, b in zip(q_vec, doc_vecs[0]))
            sim_weather = sum(a * b for a, b in zip(q_vec, doc_vecs[1]))
            self.assertGreater(sim_thyroid, sim_weather)
        finally:
            if prev_hf is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_hf
            if prev_tf is None:
                os.environ.pop("TRANSFORMERS_OFFLINE", None)
            else:
                os.environ["TRANSFORMERS_OFFLINE"] = prev_tf


if __name__ == "__main__":
    unittest.main()
