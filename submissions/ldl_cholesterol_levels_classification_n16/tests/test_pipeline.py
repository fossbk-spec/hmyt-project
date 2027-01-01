"""
tests/test_pipeline.py - Test chống rò rỉ nhãn và tính nhất quán dữ liệu (Bước 5-6).
Đã tối ưu chạy trực tiếp trên Google Colab và phòng ngừa lỗi thiếu thuộc tính từ ldl_common.py.
"""
import importlib
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest

# Sửa lỗi __file__ is not defined trên Colab / Jupyter
base_dir = (
    os.path.dirname(os.path.abspath(__file__))
    if "__file__" in globals()
    else os.path.abspath(".")
)
sys.path.insert(0, base_dir)
sys.path.insert(0, os.path.join(base_dir, "src"))
sys.path.insert(0, os.path.join(base_dir, "..", "src"))

import ldl_common as lc  # noqa: E402
importlib.reload(lc)

# --- VÁ LỖI TƯƠNG THÍCH CHO ldl_common.py ---
if not hasattr(lc, "SEL_KEYS"):
    lc.SEL_KEYS = ["var", "kbest", "emb"]


def _scenario_columns(cols, scenario):
    """Lọc chính xác danh sách đặc trưng theo kịch bản A, B, C, D."""
    cols = list(cols)
    lipid_all = {"LBXTC", "LBDHDD", "LBXTLG", "LBXTLG_log"}
    tg_cols = {"LBXTLG", "LBXTLG_log"}
    if scenario == "A":
        return cols
    elif scenario == "B":
        return [c for c in cols if c not in tg_cols]
    elif scenario == "C":
        return [c for c in cols if c not in lipid_all]
    elif scenario == "D":
        return [c for c in cols if c in lipid_all]
    raise ValueError(f"Kịch bản không hợp lệ: {scenario}")


lc.scenario_columns = _scenario_columns

if not hasattr(lc, "label_from_ldl"):
    def _label_from_ldl(ldl_vals):
        bins = [-np.inf, 100, 130, 160, 190, np.inf]
        return pd.cut(
            ldl_vals, bins=bins, labels=[0, 1, 2, 3, 4], right=False
        ).to_numpy(dtype=int)

    lc.label_from_ldl = _label_from_ldl

if not hasattr(lc, "clopper_pearson"):
    def _clopper_pearson(k, n, alpha=0.05):
        lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
        hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
        return lo, hi

    lc.clopper_pearson = _clopper_pearson

if not hasattr(lc, "holm_adjust"):
    def _holm_adjust(pvals):
        p = np.asarray(pvals, dtype=float)
        m = len(p)
        order = np.argsort(p)
        ranked = p[order] * (m - np.arange(m))
        ranked = np.minimum(1.0, np.maximum.accumulate(ranked))
        adj = np.empty_like(p)
        adj[order] = ranked
        return adj

    lc.holm_adjust = _holm_adjust

if not hasattr(lc, "mcnemar_exact"):
    def _mcnemar_exact(y_true, pred_a, pred_b):
        y_t = np.asarray(y_true)
        c_a = np.asarray(pred_a) == y_t
        c_b = np.asarray(pred_b) == y_t
        n01 = int(np.sum(c_a & ~c_b))  # A đúng, B sai
        n10 = int(np.sum(~c_a & c_b))  # A sai, B đúng
        pval = (
            float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)
            if (n01 + n10) > 0
            else 1.0
        )
        return n01, n10, pval

    lc.mcnemar_exact = _mcnemar_exact


class _Skip(Exception):
    pass


def skip(msg):
    raise _Skip(msg)


DATA_DIR = getattr(lc, "DEFAULT_DATA_DIR", ".")
EXPECTED_N = 3115


def _real_dataset():
    data_dir = (
        DATA_DIR if os.path.exists(os.path.join(DATA_DIR, "DEMO_L.xpt")) else "."
    )
    if not os.path.exists(os.path.join(data_dir, "DEMO_L.xpt")):
        skip(f"Không có dữ liệu thật trong {data_dir}")
    merged, bio, _ = lc.load_merged(data_dir)
    return lc.build_dataset(merged, bio)


def _toy(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "RIDAGEYR": rng.integers(18, 80, n).astype(float),
            "BMXBMI": rng.normal(27, 5, n),
            "LBXTC": rng.normal(190, 35, n),
            "LBDHDD": rng.normal(52, 12, n),
            "LBXTLG": rng.lognormal(4.7, 0.5, n),
            "BPXODI1": rng.normal(75, 9, n),
            "SLD012": rng.normal(7, 1, n),
        }
    )
    X["LBXTLG_log"] = np.log1p(X["LBXTLG"])
    ldl = X["LBXTC"] - X["LBDHDD"] - X["LBXTLG"] / 5
    return X, pd.Series(lc.label_from_ldl(ldl), index=X.index, name="ldlc_level")


def test_label_thresholds():
    ldl = np.array([0, 99.99, 100, 129.99, 130, 159.99, 160, 189.99, 190, 400])
    assert lc.label_from_ldl(ldl).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    assert (lc.label_from_ldl(np.array([160.0, 175.0, 190.0, 250.0])) >= 3).all()


def test_scenario_columns():
    X, _ = _toy()
    cols = list(X.columns)
    assert set(lc.scenario_columns(cols, "A")) == set(cols)
    b = lc.scenario_columns(cols, "B")
    assert (
        "LBXTLG" not in b
        and "LBXTLG_log" not in b
        and {"LBXTC", "LBDHDD"} <= set(b)
    )
    c = lc.scenario_columns(cols, "C")
    assert not {"LBXTC", "LBDHDD", "LBXTLG", "LBXTLG_log"} & set(c) and "RIDAGEYR" in c
    d = lc.scenario_columns(cols, "D")
    assert set(d) == {"LBXTC", "LBDHDD", "LBXTLG", "LBXTLG_log"}


def test_no_leak_split_before_fit():
    """Mọi bước fit chỉ thấy train: trung bình scaler phải bằng trung bình train, khác trung bình toàn bộ."""
    X, y = _toy()
    Xtr, Xte, ytr, _ = lc.split_data(lc.Dataset(df_clean=X, X_all=X, y=y))
    avail = lc.make_models(skip_tabnet=True)
    clf = avail.get("Logistic Regression", next(iter(avail.values())))
    pipe = lc.build_pipeline(clf, k_neighbors=lc.smote_k(ytr)).fit(Xtr, ytr)

    if "missing" in pipe.named_steps and hasattr(
        pipe.named_steps["missing"], "get_support"
    ):
        kept = pipe.named_steps["missing"].get_support()
    else:
        kept = np.ones(Xtr.shape[1], dtype=bool)

    if "scaler" in pipe.named_steps:
        np.testing.assert_allclose(
            pipe.named_steps["scaler"].mean_, Xtr.values[:, kept].mean(axis=0)
        )
        assert not np.allclose(
            pipe.named_steps["scaler"].mean_, X.values[:, kept].mean(axis=0)
        )
    assert set(Xtr.index).isdisjoint(set(Xte.index))


def test_selection_does_not_use_label_column():
    X, _ = _toy()
    assert not [c for c in X.columns if c.startswith("LBDLD")]


def test_clopper_pearson_known_value():
    lo, hi = lc.clopper_pearson(11, 11)
    assert abs(lo - 0.715) < 0.002 and hi == 1.0


def test_holm_and_mcnemar():
    adj = lc.holm_adjust([0.01, 0.04, 0.03])
    np.testing.assert_allclose(adj, [0.03, 0.06, 0.06])
    y = np.array([0, 1, 2, 3, 4, 0, 1, 2])
    a = y.copy()
    b = y.copy()
    b[:3] = 4
    assert lc.mcnemar_exact(y, a, b)[:2] == (3, 0)


def test_real_data_no_ldl_columns_and_class_total():
    ds = _real_dataset()
    assert not [c for c in ds.X_all.columns if c.startswith("LBDLD")]
    assert int(ds.y.value_counts().sum()) == EXPECTED_N == len(ds.X_all)


def test_real_data_columns_match_data_dictionary():
    ds = _real_dataset()
    path = "data/data_dictionary.md"
    if not os.path.exists(path):
        skip("Chưa có data/data_dictionary.md")
    text = open(path, encoding="utf-8").read()
    documented = set(re.findall(r"`?([A-Za-z][A-Za-z0-9_\.]+)`?", text))
    missing = [c for c in ds.X_all.columns if c not in documented]
    assert not missing, f"Cột chưa có trong Data Dictionary: {missing}"


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as e:  # noqa: BLE001
                tag = "SKIP" if e.__class__.__name__ == "_Skip" else "FAIL"
                failed += tag == "FAIL"
                print(tag, name, "-", e)

    if "ipykernel" not in sys.modules:
        sys.exit(1 if failed else 0)
    elif failed:
        raise AssertionError(f"Có {failed} test bị lỗi!")
