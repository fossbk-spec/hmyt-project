import unittest
import pandas as pd
from audit_leakage import compute_row_fingerprint, normalize_val, COMMON_FEATURES

class TestLeakageDetector(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(normalize_val('?'), '?')
        self.assertEqual(normalize_val(None), '?')
        self.assertEqual(normalize_val(float('nan')), '?')
        self.assertEqual(normalize_val(41.0), '41.00')
        self.assertEqual(normalize_val('41'), '41.00')
        self.assertEqual(normalize_val(' F '), 'f')

    def test_fingerprint_determinism(self):
        row1 = {c: '?' for c in COMMON_FEATURES}
        row1['age'] = 45
        row1['sex'] = 'F'
        row1['TSH'] = 2.5
        
        row2 = {c: '?' for c in COMMON_FEATURES}
        row2['age'] = '45.0'
        row2['sex'] = 'f'
        row2['TSH'] = 2.50
        
        fp1 = compute_row_fingerprint(pd.Series(row1), COMMON_FEATURES)
        fp2 = compute_row_fingerprint(pd.Series(row2), COMMON_FEATURES)
        self.assertEqual(fp1, fp2, "Normalized identical features must have identical fingerprints")

    def test_fingerprint_label_independence(self):
        row = {c: '?' for c in COMMON_FEATURES}
        row['age'] = 50
        # Fingerprint must NOT depend on class label or patient ID
        row_a = dict(row, diagnosis='negative', patient_id='100')
        row_b = dict(row, diagnosis='primary hypothyroid', patient_id='999')
        
        fp_a = compute_row_fingerprint(pd.Series(row_a), COMMON_FEATURES)
        fp_b = compute_row_fingerprint(pd.Series(row_b), COMMON_FEATURES)
        self.assertEqual(fp_a, fp_b, "Fingerprint must be independent of diagnosis label and ID")

if __name__ == '__main__':
    unittest.main()
