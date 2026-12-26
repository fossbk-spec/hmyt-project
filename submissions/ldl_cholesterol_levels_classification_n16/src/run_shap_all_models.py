
import os
import numpy as np
import pandas as pd
import sys
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import shap
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "shap"])
    import shap
import ldl_common as lc

SC = sys.argv[1] if len(sys.argv) > 1 else "A"
CLS = 4             # 4 = Very high
OUT = "reports/shap"
os.makedirs(OUT, exist_ok=True)
print(f"Thư mục lưu SHAP: {os.path.abspath(OUT)}")

# --- Dữ liệu (cùng cách chia với mọi cell khác) ---
merged, bio, _ = lc.load_merged(lc.DEFAULT_DATA_DIR)
ds = lc.build_dataset(merged, bio)
X_tr_all, X_te_all, y_tr, y_te = lc.split_data(ds)
cols = lc.scenario_columns(X_tr_all.columns, SC)
Xtr, Xte = X_tr_all[cols], X_te_all[cols]
k_nb = lc.smote_k(y_tr)
y_te_arr = np.asarray(y_te)


def shap_for_class(shap_values, c):
    """Chuẩn hoá đầu ra SHAP đa lớp: list[class] (n,f) hoặc mảng (n,f,class)."""
    if isinstance(shap_values, list):
        return np.asarray(shap_values[c])
    sv = np.asarray(shap_values)
    return sv[:, :, c] if sv.ndim == 3 else sv


def fit_and_transform(name):
    """Fit pipeline đầy đủ rồi lấy dữ liệu đã qua tiền xử lý + chọn lọc (đầu vào thật của mô hình)."""
    clf = lc.make_models(include=[name])[name]
    clf = lc.tune_model(name, clf, Xtr, y_tr, k_nb)
    pipe = lc.build_pipeline(clf, k_neighbors=k_nb).fit(Xtr, y_tr)
    selected = lc.trace_selection(pipe, cols)[0]
    names = [lc.FEATURE_DESC.get(f, f) for f in selected]
    Ztr = lc.transform_through_selection(pipe, Xtr)
    Zte = lc.transform_through_selection(pipe, Xte)
    return pipe, names, Ztr, Zte


def save_summary(sv, Z, names, model_name):
    label = lc.CLASS_NAMES[CLS]
    tag = f"{SC}_{model_name.replace(' ', '_')}_c{CLS}"
    for kind in ("dot", "bar"):
        plt.figure()
        shap.summary_plot(sv, Z, feature_names=names, plot_type=kind, show=False)
        plt.title(f"SHAP summary - {model_name}, kịch bản {SC}, lớp {label}")
        plt.tight_layout()
        plt.savefig(f"{OUT}/shap_{kind}_{tag}.png", dpi=150, bbox_inches="tight")
        lc.md_image(f"{OUT}/shap_{kind}_{tag}.png", f"SHAP {kind} - {model_name}, kịch bản {SC}, lớp {label}")
        lc.show_fig()
    imp = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(sv).mean(axis=0)})
    imp = imp.sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(f"{OUT}/shap_importance_{tag}.csv", index=False)
    print(f"  [lưu CSV] {os.path.abspath(OUT)}/shap_importance_{tag}.csv")
    return imp


ranking = {}

# --- 1) Mô hình cây: TreeExplainer (chính xác, nhanh) ---
for name in ["Random Forest", "XGBoost", "CatBoost"]:
    if name not in lc.make_models():
        continue
    print(f"\n>>> {name} (TreeExplainer)")
    pipe, names, Ztr, Zte = fit_and_transform(name)
    model = pipe.named_steps["clf"]
    model = getattr(model, "model_", model)          # CatBoostWrapper -> CatBoost thật
    sv_all = shap.TreeExplainer(model).shap_values(Zte)
    imp = save_summary(shap_for_class(sv_all, CLS), Zte, names, name)
    ranking[name] = imp.set_index("feature")["mean_abs_shap"]
    print(imp.head(8).round(4).to_string(index=False))

    # Biểu đồ bar xếp chồng cả 5 lớp (chỉ làm cho XGBoost)
    if name == "XGBoost":
        per_class = [shap_for_class(sv_all, c) for c in range(lc.N_CLASSES)]
        plt.figure()
        shap.summary_plot(per_class, Zte, feature_names=names, plot_type="bar",
                          class_names=lc.CLASS_NAMES, show=False)
        plt.title(f"SHAP - XGBoost, kịch bản {SC}, tất cả các lớp")
        plt.tight_layout()
        plt.savefig(f"{OUT}/shap_bar_allclasses_{SC}_XGBoost.png", dpi=150, bbox_inches="tight")
        lc.md_image(f"{OUT}/shap_bar_allclasses_{SC}_XGBoost.png", f"SHAP bar - XGBoost, kịch bản {SC}, tất cả các lớp")
        lc.show_fig()

# --- 2) Mạng nơ-ron (MLP, TabNet): KernelExplainer (xấp xỉ, chậm hơn) ---
rng = np.random.default_rng(lc.RANDOM_STATE)
idx_vh = np.where(y_te_arr == CLS)[0]                       # lấy TẤT CẢ ca Very high
idx_other = rng.choice(np.where(y_te_arr != CLS)[0], 120, replace=False)
idx = np.concatenate([idx_vh, idx_other])

for name in ["MLP", "TabNet"]:
    if name not in lc.make_models():
        continue
    print(f"\n>>> {name} (KernelExplainer, {len(idx)} mẫu test) - có thể mất vài phút")
    pipe, names, Ztr, Zte = fit_and_transform(name)
    model = pipe.named_steps["clf"]
    background = shap.kmeans(Ztr, 20)                       # tóm tắt train thành 20 điểm
    explainer = shap.KernelExplainer(model.predict_proba, background)
    sv_all = explainer.shap_values(Zte[idx], nsamples=200)
    imp = save_summary(shap_for_class(sv_all, CLS), Zte[idx], names, name)
    ranking[name] = imp.set_index("feature")["mean_abs_shap"]
    print(imp.head(8).round(4).to_string(index=False))

# --- 3) Bảng so sánh THỨ HẠNG đặc trưng giữa các mô hình (1 = quan trọng nhất) ---
rank_table = pd.DataFrame({m: s.rank(ascending=False) for m, s in ranking.items()})
rank_table["Thứ hạng TB"] = rank_table.mean(axis=1)
rank_table = rank_table.sort_values("Thứ hạng TB")
print(f"\n=== Thứ hạng SHAP theo mô hình - kịch bản {SC}, lớp {lc.CLASS_NAMES[CLS]} ===")
print(rank_table.round(1).to_string())
rank_table.to_csv(f"{OUT}/shap_rank_compare_{SC}_c{CLS}.csv")
print(f"  [lưu CSV] {os.path.abspath(OUT)}/shap_rank_compare_{SC}_c{CLS}.csv")


# --- 4) Hình ghép BEESWARM của các mô hình (hiện trong output + lưu vào figures/) ---
import math
import matplotlib.image as mpimg

FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)
label_slug = lc.CLASS_NAMES[CLS].lower().replace(" ", "")          # "Very high" -> "veryhigh"
bees = [(m, f"{OUT}/shap_dot_{SC}_{m.replace(' ', '_')}_c{CLS}.png") for m in ranking]
bees = [(m, f) for m, f in bees if os.path.exists(f)]
if bees:
    ncol = 3
    nrow = math.ceil(len(bees) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(7 * ncol, 5.5 * nrow), squeeze=False)
    axes = axes.ravel()
    for ax, (m, f) in zip(axes, bees):
        ax.imshow(mpimg.imread(f))
        ax.set_title(m, fontsize=16, fontweight="bold")
        ax.axis("off")
    for ax in axes[len(bees):]:
        ax.axis("off")
    fig.suptitle(f"SHAP beeswarm - kịch bản {SC}, lớp {lc.CLASS_NAMES[CLS]}", fontsize=20, fontweight="bold")
    fig.tight_layout()
    lc.show_fig(fig, save_path=f"{FIG_DIR}/shap_beeswarm_5models_{SC}_{label_slug}.png", dpi=150,
                alt="SHAP beeswarm 5 mô hình")
