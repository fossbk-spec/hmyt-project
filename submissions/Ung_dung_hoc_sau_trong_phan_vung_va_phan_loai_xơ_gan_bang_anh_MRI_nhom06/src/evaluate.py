"""Đánh giá. Ba chế độ:

1) python src/evaluate.py
   Không cần GPU. Tính lại chỉ số từ các ma trận nhầm lẫn của notebook (results/notebook_outputs.json),
   đối chiếu với số notebook đã in, rồi ghi results/metrics.csv.
2) python src/evaluate.py --predictions results/test_predictions.csv
   Không cần GPU. Tính thêm PR-AUC, Brier, ECE và vẽ đường hiệu chuẩn từ xác suất dự đoán.
   Nhận file test_predictions.csv của notebook (mức bệnh nhân) hoặc predictions_*.csv của chế độ 3 (mức lát).
3) python src/evaluate.py --infer work/alpha0.7_shape
   Chạy các checkpoint: OOF trên dev, ensemble 5 mô hình trên test. Lưu predictions_oof.csv, predictions_test.csv.
"""
import argparse
import csv
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

CLASSES, K = ["F0", "F1", "F2", "F3"], np.arange(4)
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def confusion(y, p):
    c = np.zeros((4, 4), int)
    np.add.at(c, (np.asarray(y, int), np.asarray(p, int)), 1)
    return c


def safe_div(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def from_confusion(c):
    """Mọi chỉ số suy ra được từ ma trận nhầm lẫn (hàng = thật, cột = dự đoán)."""
    c = np.asarray(c, float)
    n, d, row, col, dist = c.sum(), np.diag(c), c.sum(1), c.sum(0), np.abs(K[:, None] - K)
    prec, rec = safe_div(d, col), safe_div(d, row)
    f1 = safe_div(2 * d, row + col)
    exp = np.outer(row, col) / n
    return ({"accuracy": d.sum() / n, "balanced_accuracy": rec.mean(), "macro_f1": f1.mean(),
             "qwk": 1 - (dist ** 2 * c).sum() / (dist ** 2 * exp).sum(), "mae": (dist * c).sum() / n,
             "within_one_level": c[dist <= 1].sum() / n},
            {"precision": prec, "recall": rec, "f1": f1,
             "specificity": safe_div(n - row - col + d, n - row), "support": row})


def ci_folds(v):
    """KTC 95% Student-t quanh TRUNG BÌNH 5 fold (không phải KTC của chỉ số OOF gộp)."""
    return stats.t.interval(0.95, len(v) - 1, loc=np.mean(v), scale=stats.sem(v))


def bootstrap(patient, y, p, B=2000, seed=42):
    """KTC 95% percentile, lấy mẫu lại theo bệnh nhân."""
    rng, ids = np.random.default_rng(seed), np.unique(patient)
    cms = np.stack([confusion(y[patient == i], p[patient == i]) for i in ids])
    m = [from_confusion(cms[rng.integers(len(ids), size=len(ids))].sum(0))[0] for _ in range(B)]
    return {k: np.nanpercentile([r[k] for r in m], [2.5, 97.5]) for k in ("qwk", "accuracy", "macro_f1")}


def metrics_from_notebook():
    with open(os.path.join(RESULTS, "notebook_outputs.json"), encoding="utf-8") as f:
        nb = json.load(f)
    rows = []

    def add(split, level, scope, metric, value, ci=("", ""), method="", source=""):
        r = lambda v: v if v == "" else round(float(v), 4)
        rows.append([split, level, scope, metric, r(value), r(ci[0]), r(ci[1]), method, source])

    s = nb["segmentation"]
    src = "Notebook mục 6"
    add("seg_val", "pixel", "all", "dice", s["val_dice_best"], source=src)
    add("seg_test", "pixel", "all", "dice", s["test_dice"], source=src)
    add("seg_test", "pixel", "all", "iou", s["test_dice"] / (2 - s["test_dice"]), source="Suy ra: IoU = Dice/(2-Dice)")

    worst = 0.0
    for name, item in nb["confusion_matrices"].items():
        split, level = name.split("/")
        overall, per = from_confusion(item["matrix"])
        for k, v in item["printed"].items():        # số notebook in ra phải khớp số tính lại
            worst = max(worst, abs(overall[k] - v))
            assert abs(overall[k] - v) < 6e-5, f"{name}/{k}: notebook {v}, tính lại {overall[k]:.4f}"
        for k, v in overall.items():
            ci = item.get("ci95", {}).get(k)
            add(split, level, "all", k, v, ci or ("", ""), "bootstrap theo bệnh nhân (B=2000)" if ci else "",
                item["source"] if k in item["printed"] else "Tính từ ma trận nhầm lẫn, " + item["source"])
        for i, c in enumerate(CLASSES):
            for k, v in per.items():
                add(split, level, c, k, v[i], source="Tính từ ma trận nhầm lẫn, " + item["source"])

    for tag, split in (("folds", "oof"), ("folds_tta", "oof_tta")):
        src = "Notebook mục 12, 15" if tag == "folds" else "Notebook mục 16"
        for k in ("qwk", "accuracy"):
            v = nb[tag][k]
            for i, x in enumerate(v, 1):
                add(split, "slice", f"fold{i}", k, x, source=src)
            add(split, "slice", "fold_mean", k, np.mean(v), ci_folds(v), "Student-t quanh trung bình 5 fold", src)
            add(split, "slice", "fold_mean", k + "_sd", np.std(v), source=src + " (ddof=0)")
    for k, v in nb["oof_tta_overall"].items():
        add("oof_tta", "slice", "all", k, v, source="Notebook mục 16")
    for c, v in nb["auc_oof"].items():
        add("oof", "slice", c, "roc_auc", v, source="Notebook mục 18")
    for k, v in nb["test_extra"].items():
        add("test", *k.split("/"), v, source="Notebook mục 21b")

    out = os.path.join(RESULTS, "metrics.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("split,level,scope,metric,value,ci_low,ci_high,ci_method,source".split(","))
        w.writerows(rows)
    print(f"Khớp notebook (sai lệch lớn nhất {worst:.1e}). Đã ghi {len(rows)} dòng vào {out}")


def probability_metrics(y, P, tag):
    """PR-AUC, ROC-AUC, Brier, ECE. Brier đa lớp = trung bình tổng bình phương sai số trên 4 lớp (0-2)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import average_precision_score, roc_auc_score
    Y = np.eye(4)[y]
    out = {f"pr_auc_{c}": average_precision_score(Y[:, i], P[:, i]) for i, c in enumerate(CLASSES)}
    out["pr_auc_macro"] = np.mean([out[f"pr_auc_{c}"] for c in CLASSES])
    out.update({f"roc_auc_{c}": roc_auc_score(Y[:, i], P[:, i]) for i, c in enumerate(CLASSES)})
    out["roc_auc_macro"] = np.mean([out[f"roc_auc_{c}"] for c in CLASSES])
    out["brier_multiclass"] = ((P - Y) ** 2).sum(1).mean()
    conf, hit, bins = P.max(1), P.argmax(1) == y, np.linspace(0, 1, 11)
    b = np.clip(np.digitize(conf, bins[1:-1]), 0, 9)
    pts = [(conf[b == i].mean(), hit[b == i].mean(), (b == i).sum()) for i in range(10) if (b == i).any()]
    out["ece_10bins"] = sum(n * abs(a - h) for a, h, n in pts) / len(y)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color="#1565C0")
    for a, h, n in pts:
        ax.annotate(f"n={n}", (a, h), textcoords="offset points", xytext=(6, -10), fontsize=8)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Độ tự tin trung bình", ylabel="Tỷ lệ đúng", title=f"Hiệu chuẩn: {tag}")
    fig.tight_layout()
    path = os.path.join(RESULTS, "figures", f"calibration_{tag}.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("Đã lưu", path)
    return out


def evaluate_predictions(path):
    d, tag = pd.read_csv(path), os.path.splitext(os.path.basename(path))[0]
    if "vote" in d:                                   # test_predictions.csv của notebook, mức bệnh nhân
        sets = {"patient": (d.patient_id.values, d.y.values, d.vote.values, d[[f"p{i}" for i in K]].values)}
    else:
        g = d.groupby("patient_id")
        cols = [f"prob_{c}" for c in CLASSES]
        sets = {"slice": (d.patient_id.values, d.y_true.values, d.y_pred.values, d[cols].values),
                "patient": (np.array(list(g.groups)), g.y_true.first().values,
                            g.y_pred.agg(lambda s: s.mode().iloc[0]).values, g[cols].mean().values)}
    rows = []
    for level, (pid, y, p, P) in sets.items():
        P = P / P.sum(1, keepdims=True)
        overall, _ = from_confusion(confusion(y, p))
        ci = bootstrap(pid, y, p)
        for k, v in {**overall, **probability_metrics(y, P, f"{tag}_{level}")}.items():
            lo, hi = ci.get(k, ("", ""))
            rows.append([level, k, v, lo, hi])
    out = os.path.join(RESULTS, f"metrics_{tag}.csv")
    r = pd.DataFrame(rows, columns=["level", "metric", "value", "ci_low", "ci_high"])
    r.to_csv(out, index=False, float_format="%.4f")
    print(r.to_string(index=False), "\nĐã ghi", out)


def infer(run, kind, smoke):
    import torch
    from torch.utils.data import DataLoader

    import common as C
    C.CFG.PRETRAINED = False                          # trọng số lấy từ checkpoint
    C.CFG.NUM_WORKERS = 0 if smoke else C.CFG.NUM_WORKERS

    @torch.no_grad()
    def predict(f, df):
        m = C.Classifier(kind).to(C.CFG.DEVICE)
        m.load_state_dict(torch.load(os.path.join(run, f"{kind}_fold{f}_best.pth"), map_location=C.CFG.DEVICE))
        m.eval()
        ld = DataLoader(C.LiverDataset(df, C.plain_tfms), batch_size=32, num_workers=C.CFG.NUM_WORKERS)
        return np.concatenate([torch.softmax(m(x.to(C.CFG.DEVICE)).float(), 1).cpu().numpy() for x, _ in ld])

    def save(df, P, name):
        o = pd.DataFrame({"patient_id": df.patient_id, "slice": df.image_path.map(os.path.basename),
                          "fold": df.fold, "y_true": df.diagnosis, "y_pred": P.argmax(1)})
        o[[f"prob_{c}" for c in CLASSES]] = P
        o.to_csv(os.path.join(RESULTS, name), index=False, float_format="%.6f")
        evaluate_predictions(os.path.join(RESULTS, name))

    dev, test = (pd.read_csv(os.path.join(run, n)) for n in ("dev.csv", "test.csv"))
    assert set(dev.patient_id).isdisjoint(test.patient_id), "Trùng bệnh nhân giữa dev và test"
    pre = "" if kind == "hybrid" else kind + "_"
    P = np.zeros((len(dev), 4))
    for f in range(1, 6):
        P[(dev.fold == f).values] = predict(f, dev[dev.fold == f])
    save(dev, P, f"predictions_{pre}oof.csv")
    save(test, np.mean([predict(f, test) for f in range(1, 6)], 0), f"predictions_{pre}test.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions")
    ap.add_argument("--infer", metavar="RUN_DIR")
    ap.add_argument("--model", default="hybrid", choices=["hybrid", "densenet", "vit"])
    ap.add_argument("--results-dir", default=RESULTS)
    ap.add_argument("--smoke-test", action="store_true")
    a = ap.parse_args()
    RESULTS = a.results_dir
    os.makedirs(os.path.join(RESULTS, "figures"), exist_ok=True)
    if a.predictions:
        evaluate_predictions(a.predictions)
    elif a.infer:
        infer(a.infer, a.model, a.smoke_test)
    else:
        metrics_from_notebook()
