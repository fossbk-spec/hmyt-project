"""Script đánh giá hiệu năng bộ 9 quy tắc C5.0 trên Allhypo (972 test & 864 clean holdout).

Tuân thủ DEC-004:
- Đánh giá trên toàn bộ tập `allhypo.test` (972 ca) và tập holdout sạch (864 ca, loại trừ 108 ca
  trong `rule_based/audit/processed/exclusion_candidates.csv`).
- Đối chiếu cả hai chế độ `fti_mode="calculated"` (kèm fallback) và `fti_mode="recorded"`.
- Theo dõi riêng các ca `out_of_scope` (`secondary hypothyroid`) và cờ `SUSPECT_SECONDARY_HYPOTHYROID`.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from rule_based.data_adapter import AdaptedRecord, DataAdapter, FTIMode
from rule_based.rule_engine import RuleEngine, RulePrediction

_IN_SCOPE_LABELS = ["negative", "compensated", "primary"]


def load_exclusion_ids(exclusion_csv: Path) -> set[str]:
    """Đọc danh sách `patient_id` đề xuất loại trừ cho tập holdout sạch 864 ca."""
    excluded: set[str] = set()
    with exclusion_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = str(row.get("patient_id", "")).strip()
            if pid:
                excluded.add(pid)
    return excluded


def evaluate_subset(
    records: list[AdaptedRecord],
    predictions: list[RulePrediction],
    subset_name: str,
    fti_mode: FTIMode,
) -> dict[str, Any]:
    """Tính toán toàn bộ chỉ số đánh giá cho một tập con bản ghi."""
    in_scope_pairs = [
        (rec, pred)
        for rec, pred in zip(records, predictions)
        if rec.c5_target in _IN_SCOPE_LABELS
    ]
    out_of_scope_pairs = [
        (rec, pred)
        for rec, pred in zip(records, predictions)
        if rec.c5_target == "out_of_scope"
    ]

    y_true = [rec.c5_target for rec, _ in in_scope_pairs]
    y_pred = [pred.predicted_class for _, pred in in_scope_pairs]

    n_total = len(in_scope_pairs)
    default_count = sum(1 for _, pred in in_scope_pairs if pred.is_default)
    conflict_count = sum(1 for _, pred in in_scope_pairs if pred.has_conflict)
    tie_broken_count = sum(1 for _, pred in in_scope_pairs if pred.tie_broken)
    alert_count = sum(1 for _, pred in in_scope_pairs if pred.clinical_alert is not None)
    oos_alert_count = sum(1 for _, pred in out_of_scope_pairs if pred.clinical_alert is not None)

    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=_IN_SCOPE_LABELS, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=_IN_SCOPE_LABELS).tolist()
    cls_report = classification_report(
        y_true,
        y_pred,
        labels=_IN_SCOPE_LABELS,
        output_dict=True,
        zero_division=0,
    )

    return {
        "subset": subset_name,
        "fti_mode": fti_mode,
        "n_in_scope": n_total,
        "n_out_of_scope": len(out_of_scope_pairs),
        "out_of_scope_alerts": oos_alert_count,
        "accuracy": round(float(acc), 6),
        "balanced_accuracy": round(float(bal_acc), 6),
        "macro_f1": round(float(macro_f1), 6),
        "rule_coverage": round((n_total - default_count) / n_total, 6) if n_total else 0.0,
        "default_rate": round(default_count / n_total, 6) if n_total else 0.0,
        "conflict_rate": round(conflict_count / n_total, 6) if n_total else 0.0,
        "tie_broken_count": tie_broken_count,
        "clinical_alert_count": alert_count,
        "labels_order": _IN_SCOPE_LABELS,
        "confusion_matrix": cm,
        "per_class": {
            lbl: {
                "precision": round(float(cls_report[lbl]["precision"]), 6),
                "recall": round(float(cls_report[lbl]["recall"]), 6),
                "f1_score": round(float(cls_report[lbl]["f1-score"]), 6),
                "support": int(cls_report[lbl]["support"]),
            }
            for lbl in _IN_SCOPE_LABELS
        },
    }


def run_evaluation(repo_root: Path | None = None) -> list[dict[str, Any]]:
    """Chạy đánh giá đầy đủ trên `allhypo.test` (972) và clean holdout (864)."""
    root = repo_root if repo_root is not None else Path(__file__).resolve().parent.parent
    test_path = root / "data" / "allhypo.test"
    exclusion_path = root / "rule_based" / "audit" / "processed" / "exclusion_candidates.csv"

    excluded_ids = load_exclusion_ids(exclusion_path)
    engine = RuleEngine()
    results: list[dict[str, Any]] = []

    for mode in ("calculated", "recorded"):
        adapter = DataAdapter(fti_mode=mode, fallback_to_recorded_fti=True)
        test_records = adapter.load_allhypo_file(test_path)
        test_preds = engine.predict_batch(test_records)

        results.append(evaluate_subset(test_records, test_preds, "allhypo_test_972", mode))

        clean_pairs = [
            (rec, pred)
            for rec, pred in zip(test_records, test_preds)
            if rec.record_id not in excluded_ids
        ]
        clean_records = [rec for rec, _ in clean_pairs]
        clean_preds = [pred for _, pred in clean_pairs]
        results.append(evaluate_subset(clean_records, clean_preds, "clean_holdout_864", mode))

    return results


if __name__ == "__main__":
    summary = run_evaluation()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
