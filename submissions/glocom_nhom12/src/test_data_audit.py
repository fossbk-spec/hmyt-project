"""Synthetic fixture tests for development-only data audit; never access real data."""
import json
import tempfile
import unittest
from pathlib import Path
from verify_authorized_data import audit
from export_tensorboard_history import history_rows

class TestDataAudit(unittest.TestCase):
    def fixture(self, root, dupe=False):
        for split in ("train","val"):
            path=root/split
            (path/"Images_Cropped").mkdir(parents=True)
            rows={}
            for k in range(400):
                name=f"{split}{k}.png"
                if dupe and split=="val" and k==0: name="train0.png"
                rows[str(k)]={"ImgName":name,"Label":int(k>=360)}
                (path/"Images_Cropped"/name).write_bytes(f"synthetic {split} {k}".encode())
            (path/"index.json").write_text(json.dumps(rows))
    def test_valid(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t); self.fixture(path)
            r=audit(path)
            self.assertEqual(r["splits"]["train"]["counts"],[360,40])
            self.assertEqual(r["exact_file_hash_overlap"],0)
            self.assertTrue(r["not_patient_level_audit"])
    def test_duplicate_basename(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t); self.fixture(path,True)
            with self.assertRaises(ValueError): audit(path)
    def test_actual_history(self):
        p=Path(__file__).with_name("history")
        self.assertEqual([len(history_rows(p/f"fold{k}_history.csv")) for k in range(5)],[30]*5)

if __name__=="__main__": unittest.main()
