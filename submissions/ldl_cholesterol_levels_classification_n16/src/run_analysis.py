
import argparse
import itertools
import os
import sys
import importlib

import sys
import matplotlib
if "ipykernel" not in sys.modules:      # script/terminal: ghi file; notebook: hiện ảnh trực tiếp
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, r2_score, cohen_kappa_score, make_scorer, f1_score, accuracy_score, balanced_accuracy_score, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_score, cross_validate
from sklearn.dummy import DummyClassifier
from scipy.stats import beta as beta_dist

# Đảm bảo nạp đúng ldl_common
sys.path.insert(0, os.path.abspath("."))
import ldl_common as lc



importlib.reload(lc)   # nạp lại ldl_common.py mới nhất

# [SỬA] Không còn "vá thầm" bằng hàm dự phòng (từng làm các cột CI95 thành NaN mà không báo lỗi).
# Nếu ldl_common cũ/rút gọn bị nạp, báo lỗi rõ ràng để chạy lại cell ldl_common rồi Restart kernel.
_REQUIRED = ['bootstrap_ci', 'add_bootstrap_cols', 'macro_f1', 'qwk', 'qwk_scorer',
             'stratified_bootstrap_indices',
             'evaluate_model', 'metrics_from_preds', 'auc_ovr', 'brier_multiclass',
             'mcnemar_exact', 'holm_adjust', 'show_table', 'show_confusion_grid',
             'SEL_KEYS', 'STAGE_INFO']
_missing = [n for n in _REQUIRED if not hasattr(lc, n)]
if _missing:
    raise ImportError(f"ldl_common.py đang nạp thiếu: {_missing}. "
                      "Hãy chạy lại cell ldl_common (%%writefile) rồi Restart kernel.")

# Thứ tự cột của bảng tổng kết (giống output V1)
SUMMARY_ORDER = ['Model', 'CV macro-F1', 'CV macro-F1 SD', 'CV QWK', 'Test accuracy', 'Test macro-F1',
                 'Test weighted-F1', 'Test balanced-acc', 'Test QWK', 'within_1_class', 'MAE_class',
                 'Recall (Very High)', 'F1 (Very High)', 'macro-F1 CI95_lo', 'macro-F1 CI95_hi',
                 'QWK CI95_lo', 'QWK CI95_hi', 'Acc CI95_lo', 'Acc CI95_hi',
                 'Weighted macro-F1 (survey)', 'Weighted accuracy (survey)',
                 'CV weighted-F1', 'CV QWK SD', 'AUC OvR', 'Brier']

CLEAN_NAMES = {
    "LBXTC": "Total Cholesterol", "LBDHDD": "HDL Cholesterol", "LBXTLG": "Triglycerides",
    "LBXTLG_log": "Triglycerides (Log)", "RIDAGEYR": "Age", "RIAGENDR": "Sex", "BMXBMI": "BMI",
    "BMXWT": "Weight", "BMXHT": "Standing Height", "BMXWAIST": "Waist Circumference",
    "BMXLEG": 'Upper Leg Length', "BMXARML": "Upper Arm Length",
    "BPXOSY1": "Systolic BP (Meas 1)", "BPXODI1": "Diastolic BP (Meas 1)",
    "BPXOPLS1": "Pulse Rate (Meas 1)", "INDFMPIR": "Poverty Income Ratio",
    "DMDEDUC2": "Education Level", "DMDBORN4": "Country of Birth", "DMDMARTZ": "Marital Status",
    "DMDHHSIZ": "Household Size", "DMQMILIZ": "Served in US military", "SLD012": "Average Sleep Duration",
    "PAD680": "Sedentary Time", "PAD790Q": "Vigorous Activity", "SMQ020": "Smoking Status",
}

def readable(col):
    return CLEAN_NAMES.get(col, lc.FEATURE_DESC.get(col, col))

def feature_selection_outputs(X_train, y_train, out, tag):
    report, stage_log = lc.feature_selection_report(X_train, y_train)
    print("\nNhật ký loại bỏ theo từng bước:")
    print(stage_log.to_string(index=False))
    selected = report[report["status"] == "kept"].copy()
    sort_col = "RF_importance" if lc.USE_EMBEDDED else "F_score"
    selected = selected.sort_values(sort_col, ascending=False)
    print(f"\nĐặc trưng được chọn ({len(selected)}):")
    print(selected[["feature", "description", "F_score", "p_value", "RF_importance"]].round(4).to_string(index=False))
    sb = lc.selection_stability(X_train, y_train)
    print("\nĐộ ổn định khi chọn (qua 5 fold):")
    print(sb.rename(index=readable).to_string())
    report.to_csv(f"{out}/feature_selection_report_{tag}.csv", index=False)
    stage_log.to_csv(f"{out}/feature_selection_log_{tag}.csv", index=False)
    sb.to_csv(f"{out}/feature_selection_stability_{tag}.csv")
    plot_df = selected.sort_values(sort_col).copy()
    plot_df["readable_name"] = plot_df["feature"].map(readable)
    plt.figure(figsize=(8.5, 0.42 * len(plot_df) + 1.5))
    plt.barh(plot_df["readable_name"], plot_df[sort_col])
    plt.xlabel(sort_col)
    plt.title(f"Selected features - scenario {tag}")
    plt.tight_layout()
    plt.savefig(f"{out}/feature_selection_selected_{tag}.png", dpi=150)
    plt.close()

def save_confusion_matrix(y_true, y_pred, out_dir, scenario, model_name):
    """Vẽ và lưu ma trận nhầm lẫn dạng CSV và PNG vào thư mục báo cáo."""
    labels = getattr(lc, "CLASS_NAMES", ["Optimal", "Near optimal", "Borderline high", "High", "Very high"])
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    safe_name = model_name.replace(" ", "_")

    # 1. Lưu bảng CSV số liệu chi tiết
    cm_df = pd.DataFrame(
        cm,
        index=[f"True: {l}" for l in labels],
        columns=[f"Pred: {l}" for l in labels]
    )
    csv_path = os.path.join(out_dir, f"cm_{scenario}_{safe_name}.csv")
    cm_df.to_csv(csv_path)
    print(f"  [lưu CSV] {os.path.abspath(csv_path)}")

    # 2. Vẽ và lưu ảnh PNG (tương thích với matplotlib.use("Agg"))
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", values_format="d", xticks_rotation=25, colorbar=False)
    ax.set_title(f"Confusion Matrix - Scenario {scenario} ({model_name})", fontsize=11, fontweight="bold")
    plt.tight_layout()
    png_path = os.path.join(out_dir, f"cm_{scenario}_{safe_name}.png")
    plt.savefig(png_path, dpi=200)
    plt.close(fig)
    lc.md_image(png_path, f"Confusion matrix - Kịch bản {scenario} ({model_name})")

def _logistic_fit(y, x=None, offset=None, max_iter=100):
    """Hồi quy logistic 1 biến (Newton-Raphson). x=None: chỉ intercept (dùng offset). Không hội tụ -> NaN."""
    y = np.asarray(y, float)
    off = np.zeros_like(y) if offset is None else np.asarray(offset, float)
    X = np.ones((len(y), 1)) if x is None else np.column_stack([np.ones_like(y), x])
    beta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        with np.errstate(over="ignore"):
            mu = 1 / (1 + np.exp(-(X @ beta + off)))
        H = X.T @ (X * (mu * (1 - mu))[:, None])
        try:
            step = np.linalg.solve(H, X.T @ (y - mu))
        except np.linalg.LinAlgError:
            return np.full(X.shape[1], np.nan)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            return beta if np.all(np.abs(beta) < 50) else np.full(X.shape[1], np.nan)
    return np.full(X.shape[1], np.nan)


def _calib_stats(y, P):
    """[intercept (CITL), slope, Brier đa lớp] cho calibration chung (top-label)."""
    conf = np.clip(P.max(axis=1), 1e-6, 1 - 1e-6)
    correct = (P.argmax(axis=1) == y).astype(float)
    lp = np.log(conf / (1 - conf))
    intercept = _logistic_fit(correct, offset=lp)[0]          # slope cố định = 1
    slope = _logistic_fit(correct, x=lp)[1]
    brier = float(np.mean(np.sum((P - np.eye(P.shape[1])[y]) ** 2, axis=1)))
    return [intercept, slope, brier]


def save_overall_calibration(y_true, probas, out_dir, scenario, n_bins=10, min_count=10, n_boot=2000):
    """Calibration CHUNG cho cả mô hình (top-label / confidence):
    x = xác suất của lớp được dự đoán (độ tự tin), y = tỉ lệ dự đoán đúng trong bin.
    Mỗi mô hình 1 đường; bảng ECE, calibration intercept/slope, Brier đa lớp (kèm 95% CI bootstrap)."""
    y = np.asarray(y_true).astype(int)
    edges = np.linspace(0, 1, n_bins + 1)
    boot_idx = lc.stratified_bootstrap_indices(y, n_boot)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="Hoàn hảo")
    rows = []
    for name, P in probas.items():
        P = np.asarray(P)
        conf = P.max(axis=1)                       # độ tự tin = xác suất lớn nhất
        correct = (P.argmax(axis=1) == y).astype(float)
        idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
        xs, ys, ece = [], [], 0.0
        for b in range(n_bins):
            m = idx == b
            if m.any():
                ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
            if m.sum() >= min_count:               # chỉ vẽ bin đủ mẫu
                xs.append(conf[m].mean()); ys.append(correct[m].mean())
        a, s, br = _calib_stats(y, P)
        boots = np.array([_calib_stats(y[i], P[i]) for i in boot_idx])
        lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
        ax.plot(xs, ys, "o-", ms=4, lw=1.5, label=f"{name} (slope {s:.2f}, Brier {br:.4f})")
        rows.append({"Model": name, "ECE": ece,
                     "Intercept": a, "Intercept CI95": f"[{lo[0]:.3f}, {hi[0]:.3f}]",
                     "Slope": s, "Slope CI95": f"[{lo[1]:.3f}, {hi[1]:.3f}]",
                     "Brier đa lớp": br, "Brier CI95": f"[{lo[2]:.4f}, {hi[2]:.4f}]"})
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("Độ tự tin = xác suất của lớp được dự đoán")
    ax.set_ylabel("Tỉ lệ dự đoán đúng (accuracy)")
    ax.set_title(f"Calibration chung (top-label) - Kịch bản {scenario}", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    lc.show_fig(fig, save_path=os.path.join(out_dir, f"calib_overall_{scenario}.png"),
                alt=f"Calibration chung - Kịch bản {scenario}")
    tbl = pd.DataFrame(rows).sort_values("Brier đa lớp")
    lc.show_table(tbl, f"=== Calibration chung (95% CI bootstrap, B={n_boot}) ===")
    print("Lý tưởng: intercept = 0, slope = 1 (<1: quá tự tin, >1: quá rụt rè), ECE và Brier càng nhỏ càng tốt.")
    tbl.to_csv(os.path.join(out_dir, f"calibration_overall_{scenario}.csv"), index=False)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--out", default="reports/analysis")
    ap.add_argument("--scenario", default="A")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--skip-tabnet", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)

    if "ipykernel" in sys.modules:
        args = ap.parse_args([])
    else:
        args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    merged, biopro_cols, _ = lc.load_merged(args.data_dir)
    ds = lc.build_dataset(merged, biopro_cols)
    X_tr_all, X_te_all, y_tr, y_te = lc.split_data(ds)
    assert set(ds.df_clean.loc[X_tr_all.index, "SEQN"]).isdisjoint(set(ds.df_clean.loc[X_te_all.index, "SEQN"])), "Trùng SEQN giữa train và test"
    cols = lc.scenario_columns(X_tr_all.columns, args.scenario)
    Xtr, Xte = X_tr_all[cols], X_te_all[cols]
    k_nb = lc.smote_k(y_tr)

    print(f"Huấn luyện phân tích chính trên Kịch bản: {args.scenario} ({len(cols)} đặc trưng đầu vào)")
    feature_selection_outputs(Xtr, y_tr, args.out, args.scenario)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=lc.RANDOM_STATE)
    boot_idx = lc.stratified_bootstrap_indices(y_te, args.n_boot)
    results = []
    preds = {}
    cm_preds = {}
    probas = {}
    w_te = ds.weights.loc[Xte.index].values if ds.weights is not None else None

    active_clfs = lc.make_models(include=args.models, skip_tabnet=args.skip_tabnet)
    for name, clf in active_clfs.items():
        print(f"\n--- Đang chạy mô hình: {name} ---")
        clf = lc.tune_model(name, clf, Xtr, y_tr, k_nb)
        row, y_pred, proba, _ = lc.evaluate_model(name, clf, Xtr, y_tr, Xte, y_te, cv, k_nb,
                                                  boot_idx=boot_idx, sample_weight=w_te)
        results.append(row)
        if proba is not None:
            probas[name] = np.asarray(proba)
        preds[name] = y_pred
        cm_preds[name] = y_pred
        save_confusion_matrix(y_te, y_pred, args.out, args.scenario, name)   # vẫn lưu CSV + PNG vào reports

    summary = pd.DataFrame(results)
    summary = summary[[c for c in SUMMARY_ORDER if c in summary.columns] +
                      [c for c in summary.columns if c not in SUMMARY_ORDER]]
    print("\n=============================================================")
    print("                      TỔNG KẾT HIỆU NĂNG")
    print("=============================================================")
    lc.show_table(summary)                       # NaN còn lại (nếu có) hiển thị là '—'
    summary.to_csv(f"{args.out}/results_summary_{args.scenario}.csv", index=False)

    # Ma trận nhầm lẫn: đã lưu từng mô hình vào reports ở trên; ở đây hiện thêm 1 lưới hình ngay trong output
    lc.show_confusion_grid(y_te, cm_preds, title=f"Ma trận nhầm lẫn - Kịch bản {args.scenario}")

    if probas:
        save_overall_calibration(y_te, probas, args.out, args.scenario)

    # So sánh từng cặp mô hình: McNemar + hiệu chỉnh Holm (hiện trực tiếp, không lưu CSV)
    mc_rows = []
    for a, b in itertools.combinations(preds, 2):
        n01, n10, p = lc.mcnemar_exact(y_te, preds[a], preds[b])
        mc_rows.append({'A': a, 'B': b, 'A đúng B sai': n01, 'A sai B đúng': n10, 'p': p})
    if mc_rows:
        mc = pd.DataFrame(mc_rows)
        mc['p_Holm'] = lc.holm_adjust(mc['p'])
        mc['có ý nghĩa (p_Holm<0.05)?'] = mc['p_Holm'] < 0.05
        lc.show_table(mc, "=== McNemar + Holm ===", gradient_cols=['p_Holm'])

if __name__ == "__main__":
    main()
