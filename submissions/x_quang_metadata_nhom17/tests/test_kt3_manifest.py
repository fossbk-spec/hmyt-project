"""Only synthetic keys are used in manifest validation tests."""
import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest

MODULE = Path(__file__).resolve().parents[1]/'src/verify_kt3_aggregate.py'
spec = importlib.util.spec_from_file_location('kt3_verifier', MODULE)
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)


class ManifestValidationTests(unittest.TestCase):
    split = [{'role': 'train', 'patients': 1, 'images': 2},
             {'role': 'threshold', 'patients': 1, 'images': 1}]

    def rows(self):
        return [['synthetic_a', 'train', 'a.jpg'],
                ['synthetic_a', 'train', 'b.jpg'],
                ['synthetic_b', 'threshold', 'c.jpg']]

    def validate(self, rows, columns=None):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'synthetic.csv'
            with path.open('w', encoding='utf-8-sig', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(columns or ['patient_id', 'role', 'cxr_filename'])
                writer.writerows(rows)
            return verifier.validate_manifest(path, self.split)

    def test_valid_manifest(self):
        self.assertEqual(len(self.validate(self.rows())), 3)

    def test_extra_role_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Unexpected manifest role'):
            self.validate(self.rows()+[['synthetic_c', 'unreviewed', 'd.jpg']])

    def test_missing_role_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Missing manifest role'):
            self.validate(self.rows()[:2])

    def test_empty_or_padded_keys_are_rejected(self):
        for column in range(3):
            for value in ('', ' ', ' padded '):
                rows = self.rows()
                rows[0][column] = value
                with self.subTest(column=column, value=value), self.assertRaises(ValueError):
                    self.validate(rows)

    def test_duplicate_and_patient_overlap_are_rejected(self):
        rows = self.rows()
        with self.assertRaisesRegex(ValueError, 'Duplicate examination key'):
            self.validate(rows+[rows[0]])
        rows[2][0] = 'synthetic_a'
        with self.assertRaisesRegex(ValueError, 'Patient-role overlap'):
            self.validate(rows)

    def test_missing_columns_and_malformed_rows_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Missing manifest columns'):
            self.validate([], ['patient_id'])
        with self.assertRaisesRegex(ValueError, 'Malformed manifest row'):
            self.validate(self.rows()+[['synthetic_c', 'train', 'd.jpg', 'extra']])
        with self.assertRaisesRegex(ValueError, 'Empty manifest key or role'):
            self.validate([['synthetic_a', 'train']])

    def test_wrong_counts_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Image count'):
            self.validate(self.rows()[1:])
        rows = self.rows()
        rows[1][0] = 'synthetic_c'
        with self.assertRaisesRegex(ValueError, 'Patient count'):
            self.validate(rows)

    def test_duplicate_csv_headers_are_rejected(self):
        rows = [row+[row[0]] for row in self.rows()]
        with self.assertRaisesRegex(ValueError, 'Duplicate manifest columns'):
            self.validate(rows, ['patient_id', 'role', 'cxr_filename', 'patient_id'])


if __name__ == '__main__':
    unittest.main()
