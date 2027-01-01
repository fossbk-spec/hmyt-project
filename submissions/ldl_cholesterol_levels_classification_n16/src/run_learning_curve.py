"""Vẽ learning curve (Train so với Validation) để kiểm tra quá khớp.

Chỉ dùng tập train; tập test không tham gia. Mỗi fold fit lại toàn bộ pipeline
(chọn đặc trưng + SMOTE + mô hình) như trong run_analysis.py.

Cách chạy:  python src/run_learning_curve.py --scenario A
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, learning_curve

import ldl_common as lc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--out", default="results/learning_curve")
    ap.add_argument("--scenario", default="A", choices=["A", "B", "C"])
    ap.add_argument("--models", nargs="*",
                    default=["Logistic Regression", "Random Forest", "XGBoost",
                             "CatBoost", "MLP", "TabNet"])

    # Tránh lỗi khi chạy trực tiếp trên Colab/Jupyter notebook
    if 'ipykernel' in sys.modules:
        args = ap.parse_args([])
    else:
        args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    merged, biopro_cols, _ = lc.load_merged(args.data_dir)
    ds = lc.build_dataset(merged, biopro_cols)
    X_train, _, y_train, _ = lc.split_data(ds)
    X_train = X_train[lc.scenario_columns(X_train.columns, args.scenario)]
    k_nb = lc.smote_k(y_train)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=lc.RANDOM_STATE)

    models = lc.make_models(include=args.models, skip_tabnet=False)
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.8), sharey=True, squeeze=False)
    rows = []
    for ax, (name, clf) in zip(axes[0], models.items()):
        clf = lc.tune_model(name, clf, X_train, y_train, k_nb)
        sizes, tr, va = learning_curve(
            lc.build_pipeline(clf, k_neighbors=k_nb), X_train, y_train, cv=cv, scoring="f1_macro",
            train_sizes=[0.3, 0.5, 0.75, 1.0], shuffle=True, random_state=lc.RANDOM_STATE,
            n_jobs=1, error_score="raise")
        for scores, label, marker in [(tr, "Train", "o"), (va, "Validation (5-fold)", "s")]:
            mean, sd = scores.mean(axis=1), scores.std(axis=1)
            ax.plot(sizes, mean, marker=marker, label=label)
            ax.fill_between(sizes, mean - sd, mean + sd, alpha=0.2)
        ax.set_title(name)
        ax.set_xlabel("Số mẫu huấn luyện")
        ax.grid(alpha=0.3)
        for i, n in enumerate(sizes):
            rows.append({"model": name, "n_train": int(n),
                         "train_f1_macro": tr[i].mean(), "train_sd": tr[i].std(),
                         "val_f1_macro": va[i].mean(), "val_sd": va[i].std(),
                         "gap": tr[i].mean() - va[i].mean()})
        print(f"[{name}] Train {tr[-1].mean():.4f} | Validation {va[-1].mean():.4f} "
              f"| chênh {tr[-1].mean() - va[-1].mean():.4f}")
    axes[0][0].set_ylabel("Macro-F1")
    axes[0][0].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{args.out}/learning_curve_{args.scenario}.png", dpi=150)
    pd.DataFrame(rows).round(4).to_csv(f"{args.out}/learning_curve_{args.scenario}.csv", index=False)
    print(f"Đã lưu vào {args.out}/")


if __name__ == "__main__":
    main()
