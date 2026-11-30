"""
Milestone 2 – Step 5: Baseline Models
======================================
Logistic Regression + Random Forest, class_weight='balanced'.
2 cấu hình:
  A) Không có MMSE/CDR-SB/Logical Memory  (main model)
  B) Có MMSE/CDR-SB                        (ablation – expected ~1.0)

Báo cáo: Macro F1, Sensitivity/Specificity mỗi lớp, ROC-AUC,
         Confusion Matrix trên Val.
Test SET được KHÓA – không dùng trong bước này.
"""

import os, sys, warnings, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, f1_score, roc_auc_score,
    confusion_matrix, ConfusionMatrixDisplay,
    RocCurveDisplay
)
from sklearn.preprocessing import label_binarize

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from m2_feature_selection import (
    load_and_prep, DATA_PATH, TARGET_COL, ID_COL,
    ALL_FEATURES, LEAKAGE_RISK_FEATURES, FEATURE_BLOCKS
)
from m2_split import load_split, SPLIT_ARTIFACT
from m2_pipeline import (
    make_lr_pipeline, make_rf_pipeline,
    NUMERIC_FEATURES, CATEGORICAL_FEATURES, LEAKAGE_NUMERIC
)
from m2_imputation_comparison import add_protocol_indicators

CLASSES = ["CN", "MCI", "AD"]
SEED    = 42

RESULTS_DIR = "artifacts/baseline_results"
PLOTS_DIR   = "artifacts/baseline_results/plots"


# ─── Feature subsets ──────────────────────────────────────────────────────────
def get_feature_cols(config: str, df_cols):
    """
    config='main' → không có MMSE/CDR
    config='ablation' → thêm MMSE, CDRSB
    """
    num_feats = [c for c in NUMERIC_FEATURES if c in df_cols]
    cat_feats = [c for c in CATEGORICAL_FEATURES if c in df_cols]

    if config == "ablation":
        extra_num = [c for c in LEAKAGE_NUMERIC if c in df_cols]
        num_feats = num_feats + extra_num

    return num_feats, cat_feats


# ─── Metrics ──────────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred, y_prob, classes=CLASSES, pipe_classes=None):
    """Trả về dict chứa macro F1, ROC-AUC, sensitivity/specificity mỗi lớp.
    
    y_prob cột theo thứ tự pipe_classes (alphabetical: AD, CN, MCI).
    Ta cần re-order về thứ tự CLASSES (CN, MCI, AD) trước khi tính ROC.
    """
    macro_f1 = f1_score(y_true, y_pred, average="macro", labels=classes)

    # ROC-AUC OvR – cần align columns y_prob → thứ tự CLASSES
    if pipe_classes is not None:
        # reorder columns: lấy cột theo thứ tự classes
        col_order = [list(pipe_classes).index(c) for c in classes]
        y_prob_ordered = y_prob[:, col_order]
    else:
        y_prob_ordered = y_prob

    y_bin = label_binarize(y_true, classes=classes)
    auc = roc_auc_score(y_bin, y_prob_ordered, multi_class="ovr", average="macro")

    # Sensitivity (Recall) & Specificity mỗi lớp
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    n  = len(classes)
    per_class = {}
    for i, cls in enumerate(classes):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        per_class[cls] = {"sensitivity": round(sensitivity, 4),
                          "specificity": round(specificity, 4)}

    return {"macro_f1": round(macro_f1, 4),
            "roc_auc_macro": round(auc, 4),
            "per_class": per_class,
            "confusion_matrix": cm.tolist()}


def print_metrics(label, metrics):
    print(f"\n── {label} ──")
    print(f"  Macro F1      : {metrics['macro_f1']}")
    print(f"  ROC-AUC (OvR) : {metrics['roc_auc_macro']}")
    print(f"  {'Class':<6} {'Sensitivity':>13} {'Specificity':>13}")
    for cls, v in metrics["per_class"].items():
        print(f"  {cls:<6} {v['sensitivity']:>13.4f} {v['specificity']:>13.4f}")


# ─── Plots ────────────────────────────────────────────────────────────────────
def plot_confusion_matrix(y_true, y_pred, model_name, config, save_dir):
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=CLASSES, ax=ax,
        colorbar=False, cmap="Blues"
    )
    ax.set_title(f"Confusion Matrix\n{model_name} ({config})", fontsize=10)
    plt.tight_layout()
    fname = os.path.join(save_dir, f"cm_{model_name}_{config}.png")
    plt.savefig(fname, dpi=120)
    plt.close()
    return fname


def plot_roc_curves(y_true, y_prob, model_name, config, save_dir):
    y_bin = label_binarize(y_true, classes=CLASSES)
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, cls in enumerate(CLASSES):
        from sklearn.metrics import roc_curve, auc
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        auc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{cls} (AUC={auc_val:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curves (OvR)\n{model_name} ({config})")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fname = os.path.join(save_dir, f"roc_{model_name}_{config}.png")
    plt.savefig(fname, dpi=120)
    plt.close()
    return fname


# ─── Main experiment loop ─────────────────────────────────────────────────────
def run_baseline(df, split_dict):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    df_train = df.iloc[split_dict["train"]].reset_index(drop=True)
    df_val   = df.iloc[split_dict["val"]  ].reset_index(drop=True)
    # ⚠ df_test KHÔNG dùng – chỉ load để in nhắc nhở
    print("⚠ Test set bị KHÓA – không dùng trong M2. Sẽ mở khóa ở M4.")

    y_train = df_train[TARGET_COL]
    y_val   = df_val[TARGET_COL]

    all_results = {}

    for config in ["main", "ablation"]:
        num_feats, cat_feats = get_feature_cols(config, df.columns)
        X_train = df_train[num_feats + cat_feats]
        X_val   = df_val  [num_feats + cat_feats]

        print(f"\n{'='*60}")
        print(f"CONFIG: {config.upper()} "
              f"({'KHÔNG có' if config=='main' else 'CÓ'} MMSE/CDR-SB)")
        print(f"  Features: {len(num_feats)} numeric + {len(cat_feats)} cat")
        if config == "ablation":
            print("  ⚠ Kỳ vọng: accuracy ~1.0 vì MMSE/CDR là tiêu chí chẩn đoán")

        model_factories = {
            "LogisticRegression": lambda: make_lr_pipeline(
                imputer_strategy="knn",
                numeric_feats=num_feats, cat_feats=cat_feats),
            "RandomForest": lambda: make_rf_pipeline(
                imputer_strategy="knn",
                numeric_feats=num_feats, cat_feats=cat_feats),
        }

        for model_name, factory in model_factories.items():
            pipe = factory()
            pipe.fit(X_train, y_train)

            y_pred  = pipe.predict(X_val)
            y_prob  = pipe.predict_proba(X_val)
            pipe_cls = pipe.classes_  # alphabetical: ['AD', 'CN', 'MCI']

            metrics = compute_metrics(y_val, y_pred, y_prob,
                                      pipe_classes=pipe_cls)
            print_metrics(f"{model_name}", metrics)

            # Classification report
            print(classification_report(y_val, y_pred, labels=CLASSES))

            # Plots
            plot_confusion_matrix(y_val, y_pred, model_name, config, PLOTS_DIR)
            # re-order y_prob cho ROC plot
            col_order = [list(pipe_cls).index(c) for c in CLASSES]
            plot_roc_curves(y_val, y_prob[:, col_order], model_name, config, PLOTS_DIR)

            all_results[f"{model_name}_{config}"] = metrics

            # Giải thích nếu kết quả gần 1.0
            if config == "ablation" and metrics["macro_f1"] > 0.95:
                print(
                    f"\n  📌 GIẢI THÍCH: {model_name} đạt Macro F1={metrics['macro_f1']} "
                    "với cấu hình 'ablation' (có MMSE/CDR-SB).\n"
                    "  Điều này KHÔNG có nghĩa mô hình tốt – mà do MMSE và CDR-SB\n"
                    "  chính là tiêu chí lâm sàng được bác sĩ dùng để GÁN nhãn\n"
                    "  CN/MCI/AD. Đây là 'circular reasoning' / label leakage,\n"
                    "  không phản ánh khả năng dự đoán khách quan từ MRI và gen."
                )

    # Lưu kết quả
    with open(f"{RESULTS_DIR}/metrics_summary.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n✓ Kết quả lưu tại: {RESULTS_DIR}/metrics_summary.json")

    return all_results


def print_comparison_table(all_results):
    print("\n" + "=" * 70)
    print("BẢNG TỔNG HỢP KẾT QUẢ (Val set)")
    print("=" * 70)
    header = f"{'Mô hình & Config':<35} {'MacroF1':>9} {'AUC-OvR':>9}"
    print(header)
    print("-" * 70)
    for key, m in all_results.items():
        print(f"{key:<35} {m['macro_f1']:>9.4f} {m['roc_auc_macro']:>9.4f}")
    print("=" * 70)


if __name__ == "__main__":
    df = load_and_prep(DATA_PATH)
    df = add_protocol_indicators(df)

    if not os.path.exists(SPLIT_ARTIFACT):
        print("Tạo split trước...")
        import subprocess
        subprocess.run(["python", "src/m2_split.py"], check=True)

    split_dict = load_split(SPLIT_ARTIFACT)
    results    = run_baseline(df, split_dict)
    print_comparison_table(results)
