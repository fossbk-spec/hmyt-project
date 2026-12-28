"""Unit tests kiểm tra giá trị biên cho toàn bộ 9 quy tắc C5.0 và 7 ngưỡng liên tục."""

from __future__ import annotations

import unittest

from rule_based.data_adapter import DataAdapter
from rule_based.rule_engine import RuleEngine


class TestRuleEngineBoundaries(unittest.TestCase):
    """Kiểm tra từng quy tắc (1..9) tại đúng các ngưỡng biên và biến phân loại."""

    def setUp(self) -> None:
        self.engine = RuleEngine()
        self.rules = {int(r["rule_id"]): r for r in self.engine.rules}

    def test_rule_1_boundaries(self) -> None:
        # thyroid surgery == 'f', TSH > 6.0, TT4 <= 37.0
        r1 = self.rules[1]
        self.assertTrue(RuleEngine.match_rule({"thyroid surgery": "f", "TSH": 6.01, "TT4": 37.0}, r1))
        self.assertFalse(RuleEngine.match_rule({"thyroid surgery": "f", "TSH": 6.0, "TT4": 37.0}, r1))
        self.assertFalse(RuleEngine.match_rule({"thyroid surgery": "f", "TSH": 6.01, "TT4": 37.01}, r1))
        self.assertFalse(RuleEngine.match_rule({"thyroid surgery": "t", "TSH": 6.01, "TT4": 37.0}, r1))

    def test_rule_2_boundaries_both_fti_modes(self) -> None:
        # TSH > 6.0, FTI <= 65.0
        r2 = self.rules[2]
        self.assertTrue(RuleEngine.match_rule({"TSH": 6.01, "FTI": 65.0}, r2))
        self.assertFalse(RuleEngine.match_rule({"TSH": 6.0, "FTI": 65.0}, r2))
        self.assertFalse(RuleEngine.match_rule({"TSH": 6.01, "FTI": 65.01}, r2))

        adapter_calc = DataAdapter(fti_mode="calculated")
        adapter_rec = DataAdapter(fti_mode="recorded")
        raw_boundary = {"TSH": 6.01, "TT4": 65.0, "T4U": 1.0, "FTI": 65.01}
        self.assertTrue(RuleEngine.match_rule(adapter_calc.adapt_record(raw_boundary).features, r2))
        self.assertFalse(RuleEngine.match_rule(adapter_rec.adapt_record(raw_boundary).features, r2))

    def test_rule_3_boundaries(self) -> None:
        # on thyroxine == 'f', thyroid surgery == 'f', TSH > 6.0, TT4 <= 153.0, FTI > 65.0
        r3 = self.rules[3]
        base = {"on thyroxine": "f", "thyroid surgery": "f", "TSH": 6.01, "TT4": 153.0, "FTI": 65.01}
        self.assertTrue(RuleEngine.match_rule(base, r3))
        self.assertFalse(RuleEngine.match_rule({**base, "on thyroxine": "t"}, r3))
        self.assertFalse(RuleEngine.match_rule({**base, "thyroid surgery": "t"}, r3))
        self.assertFalse(RuleEngine.match_rule({**base, "TSH": 6.0}, r3))
        self.assertFalse(RuleEngine.match_rule({**base, "TT4": 153.01}, r3))
        self.assertFalse(RuleEngine.match_rule({**base, "FTI": 65.0}, r3))

    def test_rule_4_boundaries(self) -> None:
        # thyroid surgery == 'f', 6.0 < TSH <= 22.0, T3 <= 2.3, TT4 > 61.0
        r4 = self.rules[4]
        base = {"thyroid surgery": "f", "TSH": 22.0, "T3": 2.3, "TT4": 61.01}
        self.assertTrue(RuleEngine.match_rule(base, r4))
        self.assertTrue(RuleEngine.match_rule({**base, "TSH": 6.01}, r4))
        self.assertFalse(RuleEngine.match_rule({**base, "thyroid surgery": "t"}, r4))
        self.assertFalse(RuleEngine.match_rule({**base, "TSH": 6.0}, r4))
        self.assertFalse(RuleEngine.match_rule({**base, "TSH": 22.01}, r4))
        self.assertFalse(RuleEngine.match_rule({**base, "T3": 2.31}, r4))
        self.assertFalse(RuleEngine.match_rule({**base, "TT4": 61.0}, r4))

    def test_rule_5_boundaries(self) -> None:
        # TSH <= 6.0
        r5 = self.rules[5]
        self.assertTrue(RuleEngine.match_rule({"TSH": 6.0}, r5))
        self.assertTrue(RuleEngine.match_rule({"TSH": 0.01}, r5))
        self.assertFalse(RuleEngine.match_rule({"TSH": 6.01}, r5))

    def test_rule_6_boundaries(self) -> None:
        # on thyroxine == 't', FTI > 65.0
        r6 = self.rules[6]
        self.assertTrue(RuleEngine.match_rule({"on thyroxine": "t", "FTI": 65.01}, r6))
        self.assertFalse(RuleEngine.match_rule({"on thyroxine": "f", "FTI": 65.01}, r6))
        self.assertFalse(RuleEngine.match_rule({"on thyroxine": "t", "FTI": 65.0}, r6))

    def test_rule_7_boundaries(self) -> None:
        # TT4 > 153.0
        r7 = self.rules[7]
        self.assertTrue(RuleEngine.match_rule({"TT4": 153.01}, r7))
        self.assertFalse(RuleEngine.match_rule({"TT4": 153.0}, r7))

    def test_rule_8_boundaries(self) -> None:
        # TSH <= 22.0, T3 > 2.3, TT4 > 61.0
        r8 = self.rules[8]
        base = {"TSH": 22.0, "T3": 2.31, "TT4": 61.01}
        self.assertTrue(RuleEngine.match_rule(base, r8))
        self.assertFalse(RuleEngine.match_rule({**base, "TSH": 22.01}, r8))
        self.assertFalse(RuleEngine.match_rule({**base, "T3": 2.3}, r8))
        self.assertFalse(RuleEngine.match_rule({**base, "TT4": 61.0}, r8))

    def test_rule_9_and_categorical_normalization(self) -> None:
        # thyroid surgery == 't'
        r9 = self.rules[9]
        self.assertTrue(RuleEngine.match_rule({"thyroid surgery": "t"}, r9))
        self.assertTrue(RuleEngine.match_rule({"thyroid surgery": " T "}, r9))
        self.assertTrue(RuleEngine.match_rule({"thyroid surgery": True}, r9))
        self.assertFalse(RuleEngine.match_rule({"thyroid surgery": "f"}, r9))
        self.assertFalse(RuleEngine.match_rule({"thyroid surgery": "?"}, r9))
        self.assertFalse(RuleEngine.match_rule({"thyroid surgery": None}, r9))


if __name__ == "__main__":
    unittest.main()
