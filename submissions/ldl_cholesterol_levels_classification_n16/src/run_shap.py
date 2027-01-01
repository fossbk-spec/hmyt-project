
import argparse
import importlib
import os
import sys

import matplotlib
if "ipykernel" not in sys.modules:      # script/terminal: ghi file; notebook: hiện ảnh trực tiếp
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath("."))
import ldl_common as lc
importlib.reload(lc)

# --- VÁ LỖI TƯƠNG THÍCH CHO ldl_common.py ---
if not hasattr(lc, "show_fig"):
    raise ImportError("ldl_common.py chưa có show_fig. Chạy lại cell ldl_common rồi Restart kernel.")

if not hasattr(lc, "SEL_KEYS"):
    lc.SEL_KEYS = ["var", "kbest", "emb"]

if not hasattr(lc, "CLASS_NAMES"):
    lc.CLASS_NAMES = [
        "0: Optimal (<100)",
        "1: Near/Above Optimal (100-129)",
        "2: Borderline High (130-159)",
        "3: High (160-189)",
        "4: Very High (>=190)",
    ]

if not hasattr(lc, "transform_through_selection"):
    def _transform_through_selection(pipe, X):
        Xt = X
        for step_name, step_obj in pipe.steps:
            # Dừng lại trước bước lấy mẫu (SMOTE) hoặc bộ phân loại (clf)
            if step_name in ("smote", "clf") or not hasattr(step_obj, "transform"):
                break
            Xt = step_obj.transform(Xt)
        return Xt
    lc.transform_through_selection = _transform_through_selection

LIPID_COLS_ALL = {"LBXTC", "LBDHDD", "LBXTLG", "LBXTLG_log"}
TG_COLS = {"LBXTLG", "LBXTLG_log"}


def get_strict_scenario_columns(all_cols, sc):
    """Đảm bảo lọc chính xác đặc trưng theo kịch bản A/B/C."""
    all_cols = list(all_cols)
    cols = list(lc.scenario_columns(all_cols, sc))
    lipid_in_cols = set(cols) & LIPID_COLS_ALL
    if sc == "B" and (lipid_in_cols & TG_COLS):
        cols = [c for c in cols if c not in TG_COLS]
    elif sc == "C" and lipid_in_cols:
        cols = [c for c in cols if c not in LIPID_COLS_ALL]
    return cols


def shap_for_class(shap_values, c):
    """Chuẩn hoá đầu ra SHAP đa lớp: list[class] (n,f) hoặc mảng (n,f,class)."""
    if isinstance(shap_values, list):
        return np.asarray(shap_values[c])
    sv = np.asarray(shap_values)
    return sv[:, :, c] if sv.ndim == 3 else sv


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=lc.DEFAULT_DATA_DIR)
    ap.add_argument("--out", default="reports/shap")
    ap.add_argument("--scenario", default="A", choices=list(lc.SCENARIOS))
    ap.add_argument(
        "--model",
        default="XGBoost",
        choices=["XGBoost", "Random Forest", "CatBoost"],
    )
    ap.add_argument(
        "--class-index", type=int, default=4, help="0..4 (4 = Very high)"
    )

    # Sửa lỗi nhận diện tham số kernel trên Google Colab / Jupyter
    if argv is not None:
        args = ap.parse_args(argv)
    elif "ipykernel" in sys.modules:
        args = ap.parse_args([])
    else:
        args = ap.parse_args()

    try:
        import shap
    except ImportError:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "shap"])
        import shap

    os.makedirs(args.out, exist_ok=True)

    merged, biopro_cols, _ = lc.load_merged(args.data_dir)
    ds = lc.build_dataset(merged, biopro_cols)
    X_tr_all, X_te_all, y_tr, y_te = lc.split_data(ds)
    cols = get_strict_scenario_columns(X_tr_all.columns, args.scenario)
    Xtr, Xte = X_tr_all[cols], X_te_all[cols]

    clf = lc.make_models(include=[args.model], skip_tabnet=True)[args.model]
    pipe = lc.build_pipeline(clf, k_neighbors=lc.smote_k(y_tr)).fit(Xtr, y_tr)

    selected_cols = lc.trace_selection(pipe, cols)[0]
    names = [lc.FEATURE_DESC.get(f, f) for f in selected_cols]
    Z = lc.transform_through_selection(pipe, Xte)

    model = pipe.named_steps["clf"]
    model = getattr(model, "model_", model)  # CatBoostWrapper -> CatBoost thật

    explainer = shap.TreeExplainer(model)
    sv = shap_for_class(explainer.shap_values(Z), args.class_index)

    cls_label = (
        lc.CLASS_NAMES[args.class_index]
        if args.class_index < len(lc.CLASS_NAMES)
        else f"Class {args.class_index}"
    )

    for kind in ("dot", "bar"):
        plt.figure()
        shap.summary_plot(sv, Z, feature_names=names, plot_type=kind, show=False)
        plt.title(f"SHAP - {args.model}, scenario {args.scenario}, {cls_label}")
        plt.tight_layout()
        shap_png = f'{args.out}/shap_{kind}_{args.scenario}_{args.model.replace(" ", "_")}_c{args.class_index}.png'
        plt.savefig(shap_png, dpi=150, bbox_inches="tight")
        lc.md_image(shap_png, f"SHAP {kind} - {args.model}, kịch bản {args.scenario}, {cls_label}")
        lc.show_fig()                       # lưu xong thì hiện luôn trong output

    df_imp = pd.DataFrame(
        {"feature": names, "mean_abs_shap": np.abs(sv).mean(axis=0)}
    ).sort_values("mean_abs_shap", ascending=False)

    shap_csv = f'{args.out}/shap_importance_{args.scenario}_{args.model.replace(" ", "_")}_c{args.class_index}.csv'
    df_imp.to_csv(shap_csv, index=False)
    print(f"  [lưu CSV] {os.path.abspath(shap_csv)}")
    print(f"Đã lưu SHAP vào {os.path.abspath(args.out)}/")
    print(df_imp.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
