import unittest
import os
import pandas as pd
from parse_allhypo import get_allhypo_datasets, ALLHYPO_COLUMNS

class TestAllhypoParser(unittest.TestCase):
    def setUp(self):
        self.df_train, self.df_test = get_allhypo_datasets()

    def test_row_counts(self):
        self.assertEqual(len(self.df_train), 2800, "Train set must have exactly 2800 rows")
        self.assertEqual(len(self.df_test), 972, "Test set must have exactly 972 rows")

    def test_column_presence(self):
        expected_cols = [c for c in ALLHYPO_COLUMNS if c != "diagnosis_raw"] + ["diagnosis", "patient_id"]
        for col in expected_cols:
            self.assertIn(col, self.df_train.columns)
            self.assertIn(col, self.df_test.columns)

    def test_patient_id_extraction(self):
        # Patient ID should not be None and should be numeric
        self.assertIsNotNone(self.df_train['patient_id'].iloc[0])
        self.assertTrue(self.df_train['patient_id'].iloc[0].isdigit())

    def test_diagnosis_labels(self):
        valid_labels = {'negative', 'compensated hypothyroid', 'primary hypothyroid', 'secondary hypothyroid'}
        train_labels = set(self.df_train['diagnosis'].unique())
        test_labels = set(self.df_test['diagnosis'].unique())
        self.assertTrue(train_labels.issubset(valid_labels))
        self.assertTrue(test_labels.issubset(valid_labels))
        # Verify secondary count
        self.assertEqual((self.df_train['diagnosis'] == 'secondary hypothyroid').sum(), 2)
        self.assertEqual((self.df_test['diagnosis'] == 'secondary hypothyroid').sum(), 0)

if __name__ == '__main__':
    unittest.main()
