"""Unit tests cho `rag.query_router.QueryRouter`."""

from __future__ import annotations

import unittest

from rag.query_router import QueryRouter, RoutedQuery


class TestQueryRouter(unittest.TestCase):
    """Kiểm tra suy luận Rule N, lớp đơn lẻ và bảo toàn bộ lọc tường minh."""

    def setUp(self) -> None:
        self.router = QueryRouter()

    def test_infer_rule_ids_english_and_vietnamese(self) -> None:
        routed = self.router.route("Explain Rule 1 and luật 2 for TSH > 6.0")
        self.assertIsInstance(routed, RoutedQuery)
        self.assertEqual(routed.rule_ids, [1, 2])
        self.assertEqual(routed.inferred_rule_ids, [1, 2])
        self.assertIsNone(routed.predicted_class)

    def test_infer_single_class_but_not_multi_class_comparison(self) -> None:
        r_single = self.router.route("Diagnostic criteria of compensated subclinical hypothyroidism")
        self.assertEqual(r_single.predicted_class, "compensated")
        self.assertEqual(r_single.inferred_class, "compensated")

        r_compare_2 = self.router.route("How does secondary hypothyroidism differ from primary?")
        self.assertIsNone(r_compare_2.predicted_class)
        self.assertIsNone(r_compare_2.inferred_class)

        r_compare_neg = self.router.route("Disagreement between compensated and negative near threshold")
        self.assertIsNone(r_compare_neg.predicted_class)

    def test_explicit_filters_are_preserved(self) -> None:
        routed = self.router.route(
            query="Explain Rule 1 primary hypothyroidism",
            rule_ids=[3, 4],
            predicted_class="compensated",
            category="rules",
            include_references=True,
        )
        self.assertEqual(routed.rule_ids, [3, 4])
        self.assertEqual(routed.predicted_class, "compensated")
        self.assertEqual(routed.category, "rules")
        self.assertTrue(routed.include_references)
        self.assertEqual(routed.inferred_rule_ids, [])
        self.assertIsNone(routed.inferred_class)


if __name__ == "__main__":
    unittest.main()
