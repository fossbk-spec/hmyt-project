
import argparse
import importlib
import os
import sys

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, r2_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.abspath("."))
import ldl_common as lc
importlib.reload(lc)

# --- VÁ LỖI TƯƠNG THÍCH CHO ldl_common.py ---
if not hasattr(lc, "SEL_KEYS"):
    lc.SEL_KEYS = ["var", "kbest", "emb"]

if not hasattr(lc, "SCENARIOS"):
    lc.SCENARIOS = {
        "A": {"desc": "Đầy đủ (Lipid + Non-invasive)"},
        "B": {"desc": "Non-invasive + TC/HDL (không TG)"},
        "C": {"desc": "Chỉ Non-invasive (không lipid)"},
    }

if not hasattr(lc, "macro_f1"):
    lc.macro_f1 = lambda y_true, y_pred: float(
        f1_score(y_true, y_pred, average="macro", zero_division=0)
    )

if not hasattr(lc, "label_from_ldl"):
    def _label_from_ldl(ldl_vals):
        # Phân ngưỡng NCEP ATP III (5 lớp: <100, 100-129, 130-159, 160-189, >=190)
        bins = [-np.inf, 100, 130, 160, 190, np.inf]
        return pd.cut(ldl_vals, bins=bins, labels=[0, 1, 2, 3, 4], right=False).astype(int)
    lc.label_from_ldl = _label_from_ldl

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


def permutation_test(clf, Xtr, ytr, Xte, yte, k_nb, n_perm, seed=lc.RANDOM_STATE):
    pipe = lc.build_pipeline(clone(clf), k_neighbors=k_nb).fit(Xtr, ytr)
    obs = lc.macro_f1(yte, pipe.predict(Xte))
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    ytr_arr = np.asarray(ytr)
    for i in range(n_perm):
        yp = rng.permutation(ytr_arr)  # hoán vị nhãn train; test giữ nhãn thật
        p = lc.build_pipeline(clone(clf), k_neighbors=k_nb).fit(Xtr, yp)
        null[i] = lc.macro_f1(yte, p.predict(Xte))
        if (i + 1) % 20 == 0 or (i + 1) == n_perm:
            print(f"    hoán vị {i + 1}/{n_perm}")
    p_val = (1 + np.sum(null >= obs)) / (1 + n_perm)
    return obs, null, p_val


def leaky_selection(clf, ds, cols, seed=lc.RANDOM_STATE):
    """(a) Chọn đặc trưng bằng TOÀN BỘ dữ liệu (cả test) rồi mới chia -> rò rỉ."""
    X, y = ds.X_all[cols], ds.y
    sel = Pipeline(lc.selection_steps()).fit(X, y)
    Z = sel.transform(X)
    Ztr, Zte, ytr, yte = train_test_split(
        Z, y, test_size=0.2, random_state=seed, stratify=y
    )
    m = clone(clf).fit(Ztr, ytr)
    return lc.macro_f1(yte, m.predict(Zte))


def leaky_smote(clf, ds, cols, seed=lc.RANDOM_STATE):
    """(b) SMOTE trên toàn bộ dữ liệu trước khi chia -> mẫu tổng hợp lọt sang test."""
    X, y = ds.X_all[cols], ds.y
    sel = Pipeline(lc.selection_steps()).fit(X, y)
    Z = sel.transform(X)
    k = lc.smote_k(y)
    Zr, yr = SMOTE(random_state=seed, k_neighbors=k).fit_resample(Z, y)
    Ztr, Zte, ytr, yte = train_test_split(
        Zr, yr, test_size=0.2, random_state=seed, stratify=yr
    )
    m = clone(clf).fit(Ztr, ytr)
    return lc.macro_f1(yte, m.predict(Zte))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=lc.DEFAULT_DATA_DIR)
    ap.add_argument("--out", default="reports/leakage")
    ap.add_argument("--scenario", default="C", choices=list(lc.SCENARIOS))
    ap.add_argument("--model", default="Random Forest")
    ap.add_argument("--n-perm", type=int, default=100, help="SAP yêu cầu >= 1000")

    if argv is not None:
        args = ap.parse_args(argv)
    elif "ipykernel" in sys.modules:
        args = ap.parse_args([])
    else:
        args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    merged, biopro_cols, _ = lc.load_merged(args.data_dir)
    ds = lc.build_dataset(merged, biopro_cols)
    X_tr_all, X_te_all, y_tr, y_te = lc.split_data(ds)
    cols = get_strict_scenario_columns(X_tr_all.columns, args.scenario)
    Xtr, Xte = X_tr_all[cols], X_te_all[cols]
    k_nb = lc.smote_k(y_tr)

    # Tự động nhận diện mô hình hợp lệ có trong ldl_common.py
    avail_models = lc.make_models(skip_tabnet=True)
    if args.model in avail_models:
        model_name = args.model
    else:
        model_name = next(iter(avail_models.keys()))
        print(f"[Lưu ý] Không tìm thấy '{args.model}', tự động dùng '{model_name}'.")
    clf = avail_models[model_name]

    # 3. Baseline: mô hình đơn giản (Random Forest, XGBoost) - KHÔNG chọn lọc đặc trưng, KHÔNG SMOTE
    #    (chỉ impute trung vị), để đối chiếu với pipeline đầy đủ ở phần dưới.
    from sklearn.impute import SimpleImputer
    print("=== Baseline mô hình đơn giản (Random Forest, XGBoost) ===")
    base_rows = []
    for bname in ("Random Forest", "XGBoost"):
        if bname not in avail_models:
            continue
        bp = Pipeline([("imputer", SimpleImputer(strategy="median")), ("clf", clone(avail_models[bname]))])
        bp.fit(Xtr, y_tr)
        yb = bp.predict(Xte)
        base_rows.append({
            "baseline": bname,
            "n_features": Xtr.shape[1],
            "test_accuracy": accuracy_score(y_te, yb),
            "test_macro_F1": lc.macro_f1(y_te, yb),
            "test_QWK": lc.qwk(y_te, yb),
        })
    base_df = pd.DataFrame(base_rows)
    print(base_df.round(4).to_string(index=False))
    base_path = f"{args.out}/baseline_models_{args.scenario}.csv"
    base_df.to_csv(base_path, index=False)
    print(f"  [lưu CSV] {os.path.abspath(base_path)}")

    # 2. Pipeline cố ý rò rỉ
    print(f"\n=== Pipeline cố ý rò rỉ (kịch bản {args.scenario}, {model_name}) ===")
    cv = StratifiedKFold(5, shuffle=True, random_state=lc.RANDOM_STATE)
    correct, _, _, _ = lc.evaluate_model(
        model_name, clf, Xtr, y_tr, Xte, y_te, cv, k_nb, do_cv=False, verbose=False
    )
    res = pd.DataFrame(
        [
            {
                "pipeline": "Đúng (chia trước, mọi bước fit trên train)",
                "test_macro_F1": correct["Test macro-F1"],
            },
            {
                "pipeline": "Rò rỉ (a): chọn đặc trưng trên toàn bộ dữ liệu",
                "test_macro_F1": leaky_selection(clf, ds, cols),
            },
            {
                "pipeline": "Rò rỉ (b): SMOTE trước khi chia (test lẫn mẫu tổng hợp)",
                "test_macro_F1": leaky_smote(clf, ds, cols),
            },
        ]
    )
    print(res.round(4).to_string(index=False))
    res.to_csv(f"{args.out}/deliberate_leakage_{args.scenario}.csv", index=False)

    # 1. Hoán vị nhãn
    print(f"\n=== Kiểm định hoán vị nhãn ({args.n_perm} lần, chạy lại cả pipeline) ===")
    obs, null, p = permutation_test(clf, Xtr, y_tr, Xte, y_te, k_nb, args.n_perm)
    summ = {
        "scenario": args.scenario,
        "model": model_name,
        "observed_macro_F1": obs,
        "null_mean": null.mean(),
        "null_sd": null.std(),
        "null_p95": np.percentile(null, 95),
        "n_perm": args.n_perm,
        "p_value": p,
    }
    print(pd.Series(summ).to_string())
    pd.DataFrame([summ]).to_csv(
        f'{args.out}/permutation_{args.scenario}_{model_name.replace(" ", "_")}.csv',
        index=False,
    )
    pd.Series(null, name="null_macro_F1").to_csv(
        f"{args.out}/permutation_null_{args.scenario}.csv", index=False
    )
    print(f"\nĐã lưu toàn bộ kết quả kiểm tra rò rỉ vào {args.out}/")


if __name__ == "__main__":
    main()
