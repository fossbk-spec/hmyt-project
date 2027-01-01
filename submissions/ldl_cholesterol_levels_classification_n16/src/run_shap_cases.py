"""SHAP theo TỪNG CA cho lớp Very high (LDL-C >= 190): 3 ca TP + các ca FP/FN trên tập test.

Cách chọn ca (cố định trước, không chọn tay): TP có xác suất cao nhất, trung vị và thấp nhất;
FN và FP lấy tối đa --n-err ca mỗi loại, ưu tiên ca sát ranh giới 190 mg/dL.
SHAP tính trên thang xác suất: giá trị nền + tổng SHAP = P(Very high) của ca đó.

Cách chạy:  python src/run_shap_cases.py --scenario A
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

import ldl_common as lc

VH = 4                      # lớp Very high


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--out", default="results/shap_cases")
    ap.add_argument("--scenario", default="A", choices=["A", "B"])
    ap.add_argument("--model", default="Logistic Regression")
    ap.add_argument("--n-err", type=int, default=2)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    merged, biopro_cols, _ = lc.load_merged(args.data_dir)
    ds = lc.build_dataset(merged, biopro_cols)
    X_tr, X_te, y_tr, y_te = lc.split_data(ds)
    cols = lc.scenario_columns(X_tr.columns, args.scenario)
    X_tr, X_te = X_tr[cols], X_te[cols]
    k_nb = lc.smote_k(y_tr)

    # Cùng quy trình với run_analysis.py: tinh chỉnh trên train rồi fit toàn bộ train
    clf = lc.tune_model(args.model, lc.make_models(include=[args.model])[args.model], X_tr, y_tr, k_nb)
    pipe = lc.build_pipeline(clf, k_neighbors=k_nb).fit(X_tr, y_tr)
    feats = list(lc.trace_selection(pipe, cols)[0])
    proba, pred = pipe.predict_proba(X_te), np.asarray(pipe.predict(X_te)).ravel()
    y, p = np.asarray(y_te), proba[:, VH]
    ldl = ds.df_clean.loc[X_te.index, "LBDLDL"].to_numpy()

    tp = np.where((y == VH) & (pred == VH))[0]
    fn = np.where((y == VH) & (pred != VH))[0]
    fp = np.where((y != VH) & (pred == VH))[0]
    print(f"Very high: TP={len(tp)}, FN={len(fn)}, FP={len(fp)}")
    tp = tp[np.argsort(-p[tp], kind="stable")]
    chosen = [("TP", i) for i in dict.fromkeys([tp[0], tp[len(tp) // 2], tp[-1]])]
    for kind, idx in (("FN", fn), ("FP", fp)):
        chosen += [(kind, i) for i in idx[np.argsort(np.abs(ldl[idx] - 190))][:args.n_err]]

    Z_tr = np.asarray(lc.transform_through_selection(pipe, X_tr))
    Z_te = np.asarray(lc.transform_through_selection(pipe, X_te))
    model = pipe.named_steps["clf"]
    background = shap.sample(Z_tr, 100, random_state=lc.RANDOM_STATE)
    explainer = shap.explainers.Exact(lambda z: model.predict_proba(z)[:, VH],
                                      shap.maskers.Independent(background, max_samples=100))
    ex = explainer(Z_te[[i for _, i in chosen]])

    names = [lc.FEATURE_DESC.get(f, f) for f in feats]
    ncols = 3
    nrows = int(np.ceil(len(chosen) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.6 * ncols, 3.9 * nrows), squeeze=False)
    rows, count = [], {}
    for j, (kind, i) in enumerate(chosen):
        count[kind] = count.get(kind, 0) + 1
        case = f"{kind}{count[kind]}"
        sv, base = ex.values[j], float(np.ravel(ex.base_values)[j])
        assert abs(base + sv.sum() - p[i]) < 1e-6, "SHAP không cộng đúng bằng xác suất dự đoán"
        raw = X_te.iloc[i]
        order = np.argsort(np.abs(sv))
        ax = axes[j // ncols][j % ncols]
        labels = [f"{names[k]} = " + ("thiếu" if pd.isna(raw[feats[k]]) else f"{raw[feats[k]]:.4g}") for k in order]
        ax.barh(range(len(order)), sv[order], color=np.where(sv[order] > 0, "#c0392b", "#2e6da4"))
        ax.set_yticks(range(len(order)), labels, fontsize=8)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(f"{case}: LDL-C {ldl[i]:.0f}, thật {lc.CLASS_NAMES[y[i]]}\n"
                     f"đoán {lc.CLASS_NAMES[pred[i]]}, P(Very high) = {p[i]:.2f}", fontsize=9)
        ax.set_xlabel("SHAP (thay đổi P(Very high))", fontsize=8)
        rows += [{"case": case, "ldl_c": ldl[i], "true": lc.CLASS_NAMES[y[i]], "pred": lc.CLASS_NAMES[pred[i]],
                  "p_very_high": p[i], "base_value": base, "feature": names[k],
                  "value": raw[feats[k]], "shap": sv[k]} for k in order[::-1]]
    for ax in axes.ravel()[len(chosen):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(f"{args.out}/shap_cases_{args.scenario}.png", dpi=150)
    out = pd.DataFrame(rows)
    out.round(4).to_csv(f"{args.out}/shap_cases_{args.scenario}.csv", index=False)
    print(out.groupby("case", sort=False).head(4)
             [["case", "ldl_c", "true", "pred", "p_very_high", "feature", "value", "shap"]].round(3).to_string(index=False))
    print(f"Đã lưu vào {args.out}/")


if __name__ == "__main__":
    main()
