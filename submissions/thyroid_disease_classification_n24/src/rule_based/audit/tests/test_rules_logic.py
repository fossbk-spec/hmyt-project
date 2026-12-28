import unittest
import numpy as np
import pandas as pd
from evaluate_c5_rules import check_rule_match, predict_single_row, load_rules_spec

class TestRulesLogicAndBoundary(unittest.TestCase):
    def setUp(self):
        spec = load_rules_spec()
        self.rules = spec['rules']
        self.default_class = spec['ruleset_metadata']['default_class']
        self.rules_dict = {r['rule_id']: r for r in self.rules}

    def test_rule_1_boundary(self):
        rule1 = self.rules_dict[1]
        # Condition: thyroid_surgery == f, TSH > 6, TT4 <= 37
        row_match = {'thyroid_surgery': 'f', 'TSH': 6.01, 'TT4': 37.0}
        self.assertTrue(check_rule_match(row_match, rule1))

        # Boundary fail: TSH == 6.0 (not > 6)
        row_fail_tsh = {'thyroid_surgery': 'f', 'TSH': 6.0, 'TT4': 37.0}
        self.assertFalse(check_rule_match(row_fail_tsh, rule1))

        # Boundary fail: TT4 == 37.01 (not <= 37)
        row_fail_tt4 = {'thyroid_surgery': 'f', 'TSH': 6.01, 'TT4': 37.01}
        self.assertFalse(check_rule_match(row_fail_tt4, rule1))

    def test_rule_5_boundary(self):
        rule5 = self.rules_dict[5]
        # Condition: TSH <= 6
        self.assertTrue(check_rule_match({'TSH': 6.0}, rule5))
        self.assertTrue(check_rule_match({'TSH': 0.1}, rule5))
        self.assertFalse(check_rule_match({'TSH': 6.01}, rule5))

    def test_rule_2_with_calculated_fti(self):
        rule2 = self.rules_dict[2]
        # Condition: TSH > 6, FTI <= 65
        # TT4 = 60, T4U = 1.0 -> FTI_calc = 60 <= 65 -> MATCH
        row_calc_match = {'TSH': 10.0, 'TT4': 60.0, 'T4U': 1.0, 'FTI': 70.0}
        self.assertTrue(check_rule_match(row_calc_match, rule2, use_calculated_fti=True))
        # With recorded FTI = 70 -> FAIL
        self.assertFalse(check_rule_match(row_calc_match, rule2, use_calculated_fti=False))

    def test_default_fallback(self):
        # Case where no rules apply
        # e.g. TSH is missing (NaN), thyroid_surgery = f, TT4 missing
        row_empty = {'TSH': np.nan, 'thyroid_surgery': 'f', 'TT4': np.nan}
        pred = predict_single_row(row_empty, self.rules, default_class=self.default_class)
        self.assertEqual(pred['predicted_class'], 'negative')
        self.assertTrue(pred['is_default'])

    def test_conflict_voting_resolution(self):
        # When multiple rules trigger, class with higher total vote wins
        row = {'thyroid_surgery': 'f', 'TSH': 15.0, 'TT4': 35.0, 'FTI': 50.0}
        pred = predict_single_row(row, self.rules, default_class=self.default_class)
        # Should trigger Rule 1 (primary, conf 0.970) and Rule 2 (primary, conf 0.892)
        self.assertEqual(pred['predicted_class'], 'primary')
        self.assertIn(1, pred['triggered_rule_ids'])
        self.assertIn(2, pred['triggered_rule_ids'])

if __name__ == '__main__':
    unittest.main()
