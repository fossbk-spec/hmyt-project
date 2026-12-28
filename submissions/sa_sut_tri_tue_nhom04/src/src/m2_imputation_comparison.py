"""
Milestone 2 – Step 4: Imputation Comparison
============================================
So sánh Mean / KNN / MICE bằng cách che giấu ngẫu nhiên 10–20% giá trị
đã biết của ADAS13, Composite_Memory, Hippocampus_Total,
rồi impute và tính RMSE / MAE.

Với ADNI1 (MoCA/Boston Naming/Digit Span khuyết theo protocol),
thêm biến chỉ báo protocol thay vì ngoại suy.
"""

import os, sys, warnings
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import StratifiedShuffleSplit

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m2_feature_selection import load_and_prep, DATA_PATH, TARGET_COL, ID_COL
from m2_split import load_split, SPLIT_ARTIFACT

SEED  = 42
MASK_RATE = 0.15   # che 15% giá trị đã biết

# Biến đánh giá imputation
EVAL_TARGETS = ["ADAS13", "Composite_Memory", "Hippocampus_Total"]

# Biến khuyết theo protocol ADNI1 → thêm indicator thay vì impute
PROTOCOL_MISSING_VARS = [
    "Composite_Language",     # MoCA
    "Composite_Visuospatial", # Boston Naming / Digit Span
]


# ─── MICE với IterativeImputer ────────────────────────────────────────────────
def get_mice_imputer():
    try:
        from sklearn.experimental import enable_iterative_imputer  # noqa
        from sklearn.impute import IterativeImputer
        return IterativeImputer(max_iter=10, random_state=SEED, tol=1e-3)
    except ImportError:
        print("IterativeImputer không khả dụng – bỏ qua MICE")
        return None


# ─── Helper: che giấu ngẫu nhiên ─────────────────────────────────────────────
def mask_values(series: pd.Series, rate: float, seed: int) -> pd.Series:
    """Che ngẫu nhiên `rate` tỷ lệ các giá trị KHÔNG phải NaN."""
    rng = np.random.default_rng(seed)
    known_idx = series.dropna().index
    n_mask = max(1, int(len(known_idx) * rate))
    masked_idx = rng.choice(known_idx, size=n_mask, replace=False)
    masked = series.copy()
    masked.iloc[series.index.get_indexer(masked_idx)] = np.nan
    return masked, masked_idx


# ─── Đánh giá 1 chiến lược imputation ────────────────────────────────────────
def evaluate_imputer(X_train_raw: pd.DataFrame, X_eval_raw: pd.DataFrame,
                     imputer, target_col: str, seed: int = SEED):
    """
    1. Fit imputer trên X_train_raw (CÓ thể có NaN tự nhiên).
    2. Mask target_col trong X_eval_raw.
    3. Transform bằng imputer đã fit, tính RMSE/MAE trên vùng bị che.
    """
    numeric_cols = X_train_raw.select_dtypes(include=[np.number]).columns.tolist()
    if target_col not in numeric_cols:
        return None

    X_train_num = X_train_raw[numeric_cols].copy()
    X_eval_num  = X_eval_raw[numeric_cols].copy()

    # Fit trên train
    imputer.fit(X_train_num)

    # Lấy giá trị thực trong eval
    true_series = X_eval_num[target_col].copy()
    masked_series, masked_idx = mask_values(true_series, rate=MASK_RATE, seed=seed)

    X_eval_masked = X_eval_num.copy()
    X_eval_masked[target_col] = masked_series

    # Impute
    X_imputed = imputer.transform(X_eval_masked)
    df_imputed = pd.DataFrame(X_imputed, columns=numeric_cols,
                              index=X_eval_num.index)

    col_idx = numeric_cols.index(target_col)
    true_vals    = true_series.loc[masked_idx].values
    imputed_vals = df_imputed.loc[masked_idx, target_col].values

    rmse = np.sqrt(mean_squared_error(true_vals, imputed_vals))
    mae  = mean_absolute_error(true_vals, imputed_vals)
    return {"rmse": rmse, "mae": mae, "n_masked": len(masked_idx)}


# ─── Main ─────────────────────────────────────────────────────────────────────
def run_imputation_comparison(df, split_dict):
    from m2_feature_selection import ALL_FEATURES

    avail_num = [c for c in ALL_FEATURES
                 if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]

    df_train = df.iloc[split_dict["train"]].reset_index(drop=True)
    df_val   = df.iloc[split_dict["val"]  ].reset_index(drop=True)

    X_train_raw = df_train[avail_num]
    X_val_raw   = df_val[avail_num]

    strategies = {
        "Mean":  SimpleImputer(strategy="mean"),
        "KNN-5": KNNImputer(n_neighbors=5),
    }
    mice_imp = get_mice_imputer()
    if mice_imp:
        strategies["MICE"] = mice_imp

    rows = []
    for strategy_name, imputer in strategies.items():
        for col in EVAL_TARGETS:
            if col not in avail_num:
                print(f"  [{strategy_name}] Bỏ qua '{col}' (không có trong data)")
                continue
            result = evaluate_imputer(X_train_raw, X_val_raw, imputer, col)
            if result:
                rows.append({
                    "Strategy": strategy_name,
                    "Target": col,
                    "RMSE":   round(result["rmse"], 4),
                    "MAE":    round(result["mae"], 4),
                    "N_masked": result["n_masked"],
                })

    results_df = pd.DataFrame(rows)
    print("\n" + "=" * 60)
    print("BẢNG SO SÁNH IMPUTATION (Val set, mask 15%)")
    print("=" * 60)
    print(results_df.to_string(index=False))

    # Pivot để dễ đọc
    if not results_df.empty:
        pivot = results_df.pivot_table(
            index="Target", columns="Strategy", values=["RMSE", "MAE"]
        )
        print("\nPivot RMSE:")
        print(pivot["RMSE"].round(4))
        print("\nPivot MAE:")
        print(pivot["MAE"].round(4))

    return results_df


def add_protocol_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Thêm biến chỉ báo (0/1) cho các biến khuyết theo protocol ADNI1.
    Không ngoại suy cho bệnh nhân ADNI1 – đánh dấu bằng indicator thay thế.
    """
    df = df.copy()
    for col in PROTOCOL_MISSING_VARS:
        if col in df.columns:
            indicator_col = f"{col}_missing_indicator"
            df[indicator_col] = df[col].isna().astype(int)
            print(f"  ✓ Thêm indicator: {indicator_col} "
                  f"(khuyết: {df[col].isna().sum()} / {len(df)})")
    return df


if __name__ == "__main__":
    df = load_and_prep(DATA_PATH)
    df = add_protocol_indicators(df)

    # Load split (cần chạy m2_split.py trước)
    if not os.path.exists(SPLIT_ARTIFACT):
        print(f"⚠ Chưa có {SPLIT_ARTIFACT}. Đang tạo split...")
        import subprocess
        subprocess.run(["python", "src/m2_split.py"], check=True)

    split_dict = load_split(SPLIT_ARTIFACT)
    results = run_imputation_comparison(df, split_dict)

    os.makedirs("artifacts", exist_ok=True)
    results.to_csv("artifacts/imputation_comparison.csv", index=False)
    print("\n✓ Kết quả lưu tại: artifacts/imputation_comparison.csv")
