"""Replay original per-epoch CSV histories or archived final-fold metrics into local TensorBoard.
No training, no test data, no new metrics; keep separate dashboards for epoch and fold data.
"""
import argparse
import csv
import json
import math
from pathlib import Path


def history_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"epoch", "train_loss", "valid_auc", "lr", "sec"}
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f"Missing original history columns in {path.name}")
        rows = []
        for row in reader:
            epoch = int(row["epoch"])
            vals = {key: float(row[key]) for key in required - {"epoch"}}
            if epoch < 1 or not all(math.isfinite(v) for v in vals.values()):
                raise ValueError("Invalid history value")
            if not 0 <= vals["valid_auc"] <= 1 or min(vals.values()) < 0:
                raise ValueError("Invalid metric range")
            rows.append((epoch, vals))
    if [e for e, _ in rows] != list(range(1, len(rows) + 1)) or not rows:
        raise ValueError("Epoch history must be contiguous and nonempty")
    return rows


def export(summary, out, histories=None):
    from tensorboardX import SummaryWriter
    if out.exists():
        raise FileExistsError("Choose a new output directory, never overwrite existing logs")
    metrics = json.loads(summary.read_text(encoding="utf-8"))
    folds = metrics["hybrid"]["folds"]
    if [f["fold"] for f in folds] != list(range(1, 6)) or metrics["n"] != 800:
        raise ValueError("Expected original five-fold M4 summary")
    # These are final held-out fold measurements, not epochs or new training results.
    with SummaryWriter(str(out / "archived_final_fold_metrics")) as w:
        for fold in folds:
            for metric in ("auc", "sensitivity", "specificity", "precision", "f1", "accuracy"):
                w.add_scalar("final_fold/" + metric, fold[metric], fold["fold"])
    if histories is not None:
        for f in range(5):
            path = histories / f"fold{f}_history.csv"
            rows = history_rows(path)
            with SummaryWriter(str(out / f"archived_epoch_fold{f+1}")) as w:
                for epoch, vals in rows:
                    for key, val in vals.items():
                        w.add_scalar("history/" + key, val, epoch)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path(__file__).with_name("verified_metrics_summary.json"))
    parser.add_argument("--histories", type=Path, help="Private directory of the five original history CSVs; optional")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(export(args.summary, args.out, args.histories))
