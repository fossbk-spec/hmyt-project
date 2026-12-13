"""
Milestone 2 – Step 1: Feature selection & column audit
=======================================================
Liệt kê cột giữ/bỏ + lý do, map nhãn, chia khối feature.
Output: src/config/feature_config.py  (để các bước sau import)
"""

import argparse
import pandas as pd
import json, os, sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DATA_PATH = os.environ.get("ADNI_COHORT_CSV", "adni_eda/adni_baseline_cn_mci_ad.csv")

# ─── 1. Định nghĩa bảng cột ──────────────────────────────────────────────────
# fmt: off
COLUMN_AUDIT = {
    # ── GIỮ LẠI ──────────────────────────────────────────────────────────────
    # Nhân khẩu học (Demographics)
    "Age":              {"keep": True,  "block": "demographics",  "reason": "Tuổi là yếu tố rủi ro độc lập với AD"},
    "Sex":              {"keep": True,  "block": "demographics",  "reason": "Giới tính ảnh hưởng tỷ lệ mắc và tiến triển"},
    "Education":        {"keep": True,  "block": "demographics",  "reason": "Cognitive reserve – bảo vệ chống AD"},
    "Ethnicity":        {"keep": True,  "block": "demographics",  "reason": "Kiểm soát hiệu ứng cohort; encode cẩn thận"},
    "Race":             {"keep": True,  "block": "demographics",  "reason": "Kiểm soát hiệu ứng cohort; encode cẩn thận"},

    # Nhận thức (Cognitive)
    "ADAS13":           {"keep": True,  "block": "cognitive",     "reason": "Thang đo nhận thức chính; không là tiêu chí chẩn đoán trực tiếp"},
    "ADAS11":           {"keep": True,  "block": "cognitive",     "reason": "Phiên bản ngắn của ADAS; giữ cho ablation"},
    "FAQTOTAL":         {"keep": True,  "block": "cognitive",     "reason": "Chức năng sinh hoạt hàng ngày – độc lập với DX"},
    "Composite_Memory":         {"keep": True,  "block": "cognitive", "reason": "Z-score chuẩn hóa harmonized; đại diện memory"},
    "Composite_Executive":      {"keep": True,  "block": "cognitive", "reason": "Z-score executive function"},
    "Composite_Language":       {"keep": True,  "block": "cognitive", "reason": "Z-score language"},
    "Composite_Visuospatial":   {"keep": True,  "block": "cognitive", "reason": "Z-score visuospatial"},

    # MRI
    "Hippocampus_Total":        {"keep": True,  "block": "mri",   "reason": "Tổng 2 bán cầu – dấu ấn teo não kinh điển AD"},
    "Ventricles_Total":         {"keep": True,  "block": "mri",   "reason": "Giãn não thất – thay thế teo não toàn cục"},
    "Entorhinal_Thickness_Avg": {"keep": True,  "block": "mri",   "reason": "Vùng bị tổn thương sớm nhất trong AD"},
    "BrainSegVol_to_eTIV_combat":{"keep": True, "block": "mri",   "reason": "Thể tích não hiệu chỉnh theo ICV (chuẩn hoá TIV)"},

    # Gen APOE
    "APOE4_Count":      {"keep": True,  "block": "genetics",      "reason": "Số alen ε4 (0/1/2) – yếu tố di truyền mạnh nhất với AD"},
    "GENOTYPE":         {"keep": True,  "block": "genetics",      "reason": "Giữ raw để kiểm tra; encode thành APOE4_Count khi huấn luyện"},

    # ── BỎ ──────────────────────────────────────────────────────────────────
    # ID / admin
    "RID":              {"keep": False, "block": "admin",         "reason": "ID bệnh nhân – dùng để split, không phải feature"},
    "PTID":             {"keep": False, "block": "admin",         "reason": "String ID – redundant với RID"},
    "Diagnosis_Date":   {"keep": False, "block": "admin",         "reason": "Ngày chẩn đoán – có thể leak thông tin temporal"},

    # Dẫn xuất trực tiếp từ chẩn đoán → LABEL LEAKAGE
    "MMSCORE":          {"keep": False, "block": "leakage_risk",  "reason": "MMSE là một phần tiêu chí chẩn đoán CN/MCI/AD → label leakage; chạy ablation riêng"},
    "CDGLOBAL":         {"keep": False, "block": "leakage_risk",  "reason": "CDR Global = tiêu chí chẩn đoán trực tiếp → loại bỏ"},
    "CDRSB":            {"keep": False, "block": "leakage_risk",  "reason": "CDR-SB = tiêu chí chẩn đoán trực tiếp → loại bỏ"},

    # MRI phân tách – giữ tổng hợp thay vì bilateral riêng lẻ
    "Left_Hippocampus_combat":            {"keep": False, "block": "mri_raw",  "reason": "Dẫn xuất → dùng Hippocampus_Total"},
    "Right_Hippocampus_combat":           {"keep": False, "block": "mri_raw",  "reason": "Dẫn xuất → dùng Hippocampus_Total"},
    "Left_Lateral_Ventricle_combat":      {"keep": False, "block": "mri_raw",  "reason": "Dẫn xuất → dùng Ventricles_Total"},
    "Right_Lateral_Ventricle_combat":     {"keep": False, "block": "mri_raw",  "reason": "Dẫn xuất → dùng Ventricles_Total"},
    "lh_entorhinal_thickness_combat":     {"keep": False, "block": "mri_raw",  "reason": "Dẫn xuất → dùng Entorhinal_Thickness_Avg"},
    "rh_entorhinal_thickness_combat":     {"keep": False, "block": "mri_raw",  "reason": "Dẫn xuất → dùng Entorhinal_Thickness_Avg"},
    "BrainSegVol_combat":                 {"keep": False, "block": "mri_raw",  "reason": "Raw volume không chuẩn hóa ICV; dùng ratio thay thế"},
    "Sex_Label":        {"keep": False, "block": "redundant",     "reason": "String version của Sex – redundant"},
}
# fmt: on

# ─── 2. Cấu hình feature theo cấu hình "không leakage" ──────────────────────
FEATURE_BLOCKS = {
    "demographics": ["Age", "Sex", "Education", "Ethnicity", "Race"],
    "cognitive": [
        "ADAS13", "ADAS11", "FAQTOTAL",
        "Composite_Memory", "Composite_Executive",
        "Composite_Language", "Composite_Visuospatial",
    ],
    "mri": [
        "Hippocampus_Total", "Ventricles_Total",
        "Entorhinal_Thickness_Avg", "BrainSegVol_to_eTIV_combat",
    ],
    "genetics": ["APOE4_Count"],
}

# Features cho ablation (có MMSE/CDR-SB) – chạy riêng ở step 5
LEAKAGE_RISK_FEATURES = ["MMSCORE", "CDRSB", "CDGLOBAL"]

# Tất cả features giữ lại (không leakage)
ALL_FEATURES = (
    FEATURE_BLOCKS["demographics"]
    + FEATURE_BLOCKS["cognitive"]
    + FEATURE_BLOCKS["mri"]
    + FEATURE_BLOCKS["genetics"]
)

TARGET_COL = "Diagnosis"
ID_COL = "RID"

# ─── 3. Kiểm tra & in bảng audit ─────────────────────────────────────────────
def print_audit_table(df: pd.DataFrame):
    """In bảng audit cột."""
    print("\n" + "=" * 80)
    print("BẢNG AUDIT CỘT (FEATURE AUDIT TABLE)")
    print("=" * 80)
    print(f"{'Cột':<35} {'Giữ':^5} {'Khối':<16} {'Lý do'}")
    print("-" * 80)
    for col, info in COLUMN_AUDIT.items():
        status = "✓" if info["keep"] else "✗"
        print(f"{col:<35} {status:^5} {info['block']:<16} {info['reason']}")

    print("\n── Tóm tắt ──")
    kept = [c for c, v in COLUMN_AUDIT.items() if v["keep"]]
    dropped = [c for c, v in COLUMN_AUDIT.items() if not v["keep"]]
    print(f"  Cột giữ lại : {len(kept)}  → {kept}")
    print(f"  Cột bỏ      : {len(dropped)} → {dropped}")

    # Kiểm tra cột tồn tại trong CSV
    missing_in_csv = [c for c in COLUMN_AUDIT if c not in df.columns]
    if missing_in_csv:
        print(f"\n⚠ Cột trong audit nhưng không có trong CSV: {missing_in_csv}")
    extra_in_csv = [c for c in df.columns if c not in COLUMN_AUDIT]
    if extra_in_csv:
        print(f"⚠ Cột trong CSV nhưng chưa được audit: {extra_in_csv}")


def load_and_prep(path: str = DATA_PATH) -> pd.DataFrame:
    """Load CSV, map label, trả về DataFrame sạch."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Không tìm thấy file cohort '{path}'.\n"
            f"Hãy tạo file trước bằng lệnh:\n"
            f"  python src/m1_build_cohort.py --adni-dir <thư_mục_ADNIMERGE2_data> --out-csv {DATA_PATH}\n"
            f"hoặc đặt biến môi trường ADNI_COHORT_CSV trỏ tới file CSV đã tạo."
        )
    df = pd.read_csv(path)

    # Map nhãn (phòng trường hợp file ghi "Dementia" thay vì "AD")
    label_map = {"Dementia": "AD", "CN": "CN", "MCI": "MCI", "AD": "AD"}
    df[TARGET_COL] = df[TARGET_COL].map(label_map)
    assert df[TARGET_COL].notna().all(), "Có nhãn không map được!"

    n_total = len(df)
    print(f"\nDataset: {n_total} dòng, {df.shape[1]} cột")
    print("Phân phối nhãn:")
    vc = df[TARGET_COL].value_counts()
    for cls, cnt in vc.items():
        print(f"  {cls}: {cnt} ({cnt/n_total*100:.1f}%)")

    print_audit_table(df)
    return df


def get_feature_subsets(df: pd.DataFrame):
    """Trả về X_main (không leakage) và X_leakage (có MMSE/CDR)."""
    available = [c for c in ALL_FEATURES if c in df.columns]
    available_leak = [c for c in ALL_FEATURES + LEAKAGE_RISK_FEATURES if c in df.columns]
    missing = set(ALL_FEATURES) - set(df.columns)
    if missing:
        print(f"⚠ Feature thiếu trong CSV (sẽ bỏ qua): {missing}")

    X_main = df[available].copy()
    X_leak  = df[available_leak].copy()
    y       = df[TARGET_COL].copy()
    rids    = df[ID_COL].copy()
    return X_main, X_leak, y, rids


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Milestone 2 Step 1: Feature selection & column audit")
    parser.add_argument("--data-path", default=DATA_PATH, help="Đường dẫn tới file CSV cohort baseline ADNI")
    args = parser.parse_args()

    df = load_and_prep(args.data_path)
    X_main, X_leak, y, rids = get_feature_subsets(df)
    print(f"\nX_main shape  : {X_main.shape}")
    print(f"X_leak shape  : {X_leak.shape}  (thêm MMSE/CDR cho ablation)")
    print(f"y shape       : {y.shape}")

    # Lưu config để các bước sau import
    os.makedirs("artifacts/config", exist_ok=True)
    config = {
        "feature_blocks": FEATURE_BLOCKS,
        "leakage_risk_features": LEAKAGE_RISK_FEATURES,
        "all_features": ALL_FEATURES,
        "target_col": TARGET_COL,
        "id_col": ID_COL,
        "data_path": args.data_path,
    }
    with open("artifacts/config/feature_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    print("\n✓ Lưu config → artifacts/config/feature_config.json")
