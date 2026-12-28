"""
Milestone 2 – Step 2: Patient-level stratified split
=====================================================
Chia Train/Val/Test theo RID với phân tầng nhãn.
- Tỷ lệ mục tiêu: 70 / 15 / 15 (hoặc 70/15/15)
- StratifiedGroupKFold không phù hợp cho 3-way split → dùng
  StratifiedShuffleSplit lặp 2 lần (train vs rest, rồi val vs test).
- Assert không có RID trùng giữa các tập.
- Lưu split index → artifacts/split_indices.json (để M3 dùng lại).
"""

import json, os, sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m2_feature_selection import load_and_prep, get_feature_subsets, DATA_PATH, TARGET_COL, ID_COL

SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15   # test = 1 - TRAIN_RATIO - VAL_RATIO = 0.15

SPLIT_ARTIFACT = "artifacts/split_indices.json"


def patient_level_split(df: pd.DataFrame, seed: int = SEED):
    """
    Chia dữ liệu baseline (mỗi RID = 1 dòng) theo RID với phân tầng nhãn.
    Trả về dict: {'train': [idx,...], 'val': [...], 'test': [...]}.

    Ghi chú: Vì đây là dữ liệu baseline (1 bệnh nhân = 1 dòng), mỗi dòng
    tương ứng chính xác 1 RID. Chia theo RID là biện pháp phòng ngừa nhất
    quán với thiết kế longitudinal tương lai.
    """
    rids = df[ID_COL].values
    y    = df[TARGET_COL].values

    # Kiểm tra: mỗi RID chỉ xuất hiện 1 lần (baseline dataset)
    dup = [r for r, cnt in Counter(rids).items() if cnt > 1]
    if dup:
        print(f"⚠ {len(dup)} RID xuất hiện nhiều hơn 1 lần (longitudinal). "
              "Vẫn chia theo RID để phòng ngừa leakage.")
    else:
        print("✓ Dữ liệu baseline: mỗi RID xuất hiện đúng 1 lần.")

    all_indices = np.arange(len(df))

    # Bước 1: Tách test (15%) khỏi train+val (85%)
    sss1 = StratifiedShuffleSplit(
        n_splits=1, test_size=(1 - TRAIN_RATIO - VAL_RATIO), random_state=seed
    )
    trainval_idx, test_idx = next(sss1.split(all_indices, y))

    # Bước 2: Tách val (≈15% của tổng = 15/85 của trainval) khỏi train
    val_ratio_of_trainval = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
    sss2 = StratifiedShuffleSplit(
        n_splits=1, test_size=val_ratio_of_trainval, random_state=seed
    )
    y_trainval = y[trainval_idx]
    rel_train_idx, rel_val_idx = next(sss2.split(trainval_idx, y_trainval))
    train_idx = trainval_idx[rel_train_idx]
    val_idx   = trainval_idx[rel_val_idx]

    return {
        "train": train_idx.tolist(),
        "val":   val_idx.tolist(),
        "test":  test_idx.tolist(),
    }


def assert_no_rid_overlap(df, split_dict):
    """Đảm bảo không có RID nào xuất hiện ở hai tập khác nhau."""
    sets = {k: set(df.iloc[v][ID_COL].values) for k, v in split_dict.items()}
    assert sets["train"].isdisjoint(sets["val"]), "❌ RID trùng giữa train và val!"
    assert sets["train"].isdisjoint(sets["test"]), "❌ RID trùng giữa train và test!"
    assert sets["val"].isdisjoint(sets["test"]), "❌ RID trùng giữa val và test!"
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for a, b in pairs:
        overlap = sets[a] & sets[b]
        assert len(overlap) == 0, (
            f"❌ {len(overlap)} RID trùng giữa {a} và {b}: {list(overlap)[:5]}"
        )
    print("✓ Assert passed: Không có RID nào trùng giữa Train / Val / Test.")


def print_split_table(df, split_dict):
    """In bảng Train/Val/Test."""
    label_order = ["CN", "MCI", "AD"]
    total = len(df)
    print("\n" + "=" * 65)
    print(f"{'Tập':<8} {'#BN':>6} {'#Dòng':>7}  " +
          "  ".join(f"{l:>8}" for l in label_order))
    print("-" * 65)
    for split_name, indices in split_dict.items():
        sub = df.iloc[indices]
        n = len(sub)
        vc = sub[TARGET_COL].value_counts()
        ratios = "  ".join(
            f"{vc.get(l,0):4d}({vc.get(l,0)/n*100:4.1f}%)"
            for l in label_order
        )
        # Mỗi dòng = 1 bệnh nhân (baseline), nên #BN = #Dòng
        print(f"{split_name:<8} {n:>6} {n:>7}  {ratios}")
    print(f"{'TOTAL':<8} {total:>6} {total:>7}")
    print("=" * 65)
    print("Kỳ vọng tỷ lệ nhãn: CN≈43.7% / MCI≈41.1% / AD≈15.2%")


def save_split(split_dict, path=SPLIT_ARTIFACT):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {"seed": SEED, "splits": split_dict,
               "ratios": {"train": TRAIN_RATIO, "val": VAL_RATIO,
                          "test": round(1-TRAIN_RATIO-VAL_RATIO, 4)}}
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"✓ Split indices lưu tại: {path}")


def load_split(path=SPLIT_ARTIFACT):
    with open(path) as f:
        return json.load(f)["splits"]


if __name__ == "__main__":
    os.makedirs("artifacts", exist_ok=True)
    df = load_and_prep(DATA_PATH)

    split_dict = patient_level_split(df, seed=SEED)
    assert_no_rid_overlap(df, split_dict)
    print_split_table(df, split_dict)
    save_split(split_dict)

    # Export split DataFrames cho các bước sau
    df_train = df.iloc[split_dict["train"]].reset_index(drop=True)
    df_val   = df.iloc[split_dict["val"]  ].reset_index(drop=True)
    df_test  = df.iloc[split_dict["test"] ].reset_index(drop=True)

    os.makedirs("artifacts", exist_ok=True)
    df_train.to_csv("artifacts/train.csv", index=False)
    df_val  .to_csv("artifacts/val.csv",   index=False)
    df_test .to_csv("artifacts/test.csv",  index=False)
    print("✓ Train/Val/Test CSV lưu tại artifacts/")
