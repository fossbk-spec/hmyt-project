"""Tests for the new post-hoc tools; no medical images or training."""
import json
from pathlib import Path
import tempfile
import unittest

from export_tensorboard_history import export, history_rows


class TestTracking(unittest.TestCase):
    def test_archived_fold_values(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        summary = Path(__file__).with_name("verified_metrics_summary.json")
        data = json.loads(summary.read_text())
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "events"
            export(summary, out)
            acc = EventAccumulator(str(out / "archived_final_fold_metrics")).Reload()
            for key in ("auc", "sensitivity", "specificity", "precision", "f1", "accuracy"):
                events = acc.Scalars("final_fold/" + key)
                self.assertEqual([e.step for e in events], [1, 2, 3, 4, 5])
                for e, fold in zip(events, data["hybrid"]["folds"]):
                    self.assertAlmostEqual(e.value, fold[key], places=6)
            with self.assertRaises(FileExistsError):
                export(summary, out)

    def test_history_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "synthetic.csv"
            path.write_text("epoch,train_loss,valid_auc,lr,sec\n1,0.5,0.8,0.001,1\n")
            self.assertEqual(history_rows(path)[0][0], 1)
            path.write_text("epoch,train_loss,valid_auc,lr,sec\n2,0.5,0.8,0.001,1\n")
            with self.assertRaises(ValueError):
                history_rows(path)


if __name__ == "__main__":
    unittest.main()
