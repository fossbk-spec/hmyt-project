"""
Milestone 1 – Step 0: Build Baseline Multimodal ADNI Cohort from Raw ADNIMERGE2 Tables
======================================================================================
Tích hợp các bảng lâm sàng, nhận thức, di truyền và hình ảnh học thần kinh MRI từ gói
dữ liệu gốc ADNIMERGE2 (hỗ trợ cả định dạng .rda của R và .csv đã trích xuất) để tạo ra:
  1. `adni_eda/adni_baseline_cn_mci_ad.csv` (N = 3,485 bệnh nhân baseline, 33 cột) —
     đầu vào chuẩn cho toàn bộ pipeline `m2_*`, `m3_*`, `m4_evaluation.py`.
  2. (Tùy chọn `--export-raw-eda`) `adni_eda/adni_raw_cognitive_missing_cohort.csv` —
     bảng mở rộng ghép thêm `PTDEMOG`, `MOCA`, `NEUROBAT` phục vụ phân tích EDA 3 tầng khuyết.

Cách chạy từ thư mục `submissions/sa_sut_tri_tue_nhom04/`:
    python src/src/build_cohort.py --adni-dir <đường_dẫn_thư_mục_ADNIMERGE2_data>
"""

import argparse
import hashlib
import os
import sys
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DEFAULT_OUT_CSV = "adni_eda/adni_baseline_cn_mci_ad.csv"
ADNI_MISSING_CODES = {-1, -4, "-1", "-4"}


def load_adni_table(adni_dir: str, table_name: str) -> pd.DataFrame:
    """Đọc bảng gốc ADNI từ file `<table_name>.rda` hoặc `<table_name>.csv`."""
    rda_path = os.path.join(adni_dir, f"{table_name}.rda")
    csv_path = os.path.join(adni_dir, f"{table_name}.csv")

    if os.path.exists(rda_path):
        import pyreadr
        res = pyreadr.read_r(rda_path)
        df = res[table_name] if table_name in res else next(iter(res.values()))
        return df.copy()
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path, low_memory=False)

    raise FileNotFoundError(
        f"Không tìm thấy bảng '{table_name}' (.rda hoặc .csv) trong thư mục: {adni_dir}"
    )


def clean_special_missing_codes(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Chuyển các mã khuyết quy ước của ADNI (-1, -4) thành NaN trên các cột điểm số."""
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = df[c].replace(list(ADNI_MISSING_CODES), np.nan)
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def count_apoe4_alleles(genotype_val) -> float:
    """Trích xuất số lượng bản sao alen ε4 (0, 1, hoặc 2) từ chuỗi kiểu gen APOE (vd '3/4' -> 1)."""
    if pd.isna(genotype_val):
        return np.nan
    return int(str(genotype_val).count("4"))


def build_baseline_cohort(adni_dir: str, out_csv: str = DEFAULT_OUT_CSV) -> pd.DataFrame:
    """
    Ghép nối 8 bảng gốc ADNIMERGE2 theo mã định danh bệnh nhân `RID` tại lần khám cơ sở (`PHC_Visit == 1`):
      1. ADSP_PHC_DEMODX : Nhãn chẩn đoán chuẩn hóa (CN/MCI/AD) & 5 biến nhân khẩu học
      2. APOERES         : Kiểu gen APOE & trích xuất số lượng alen APOE ε4 (0/1/2)
      3. MMSE            : Điểm MMSCORE lần khám cơ sở (chỉ dùng cho kiểm chứng rò rỉ nhãn)
      4. CDR             : CDGLOBAL & CDRSB lần khám cơ sở (chỉ dùng cho kiểm chứng rò rỉ nhãn)
      5. ADAS            : Thang đo nhận thức ADAS-Cog-11 (TOTSCORE) & ADAS-Cog-13 (TOTAL13)
      6. FAQ             : Thang đo chức năng sinh hoạt hàng ngày FAQTOTAL
      7. ADSP_PHC_COGN   : 4 điểm Z-score nhận thức đồng hiệu chỉnh (Memory, Executive, Language, Visuospatial)
      8. ADSP_PHC_T1_FS  : Thể tích & độ dày vỏ não MRI FreeSurfer hiệu chỉnh ComBat
    """
    print(f"▶ Đang đọc các bảng gốc ADNIMERGE2 từ: {adni_dir}")

    # 1. Nhân khẩu học & Nhãn chẩn đoán cơ sở (PHC_Visit == 1, PHC_Diagnosis in {1: CN, 2: MCI, 3: AD})
    demodx = load_adni_table(adni_dir, "ADSP_PHC_DEMODX")
    bl_demodx = demodx[demodx["PHC_Visit"] == 1].copy()
    bl_demodx = bl_demodx[bl_demodx["PHC_Diagnosis"].isin([1, 2, 3])].copy()
    bl_demodx["Diagnosis"] = bl_demodx["PHC_Diagnosis"].map({1: "CN", 2: "MCI", 3: "AD"})
    bl_demodx = bl_demodx[[
        "RID", "PTID", "Diagnosis",
        "PHC_Age_Diagnosis", "PHC_Sex", "PHC_Education",
        "PHC_Ethnicity", "PHC_Race", "EXAMDATE"
    ]].copy()
    bl_demodx.rename(columns={
        "PHC_Age_Diagnosis": "Age",
        "PHC_Sex": "Sex",
        "PHC_Education": "Education",
        "PHC_Ethnicity": "Ethnicity",
        "PHC_Race": "Race",
        "EXAMDATE": "Diagnosis_Date",
    }, inplace=True)

    # 2. Di truyền học APOE
    apoe = load_adni_table(adni_dir, "APOERES")
    apoe_sub = apoe[["RID", "GENOTYPE"]].dropna().drop_duplicates(subset=["RID"]).copy()
    apoe_sub["APOE4_Count"] = apoe_sub["GENOTYPE"].apply(count_apoe4_alleles)

    # 3. MMSE (lượt khám hợp lệ sớm nhất theo VISDATE)
    mmse = clean_special_missing_codes(load_adni_table(adni_dir, "MMSE"), ["MMSCORE"])
    bl_mmse = (
        mmse.sort_values(["RID", "VISDATE"])
        .dropna(subset=["MMSCORE"])
        .groupby("RID", as_index=False)
        .first()[["RID", "MMSCORE"]]
    )

    # 4. CDR (lượt khám hợp lệ sớm nhất theo VISDATE)
    cdr = clean_special_missing_codes(load_adni_table(adni_dir, "CDR"), ["CDGLOBAL", "CDRSB"])
    bl_cdr = (
        cdr.sort_values(["RID", "VISDATE"])
        .dropna(subset=["CDGLOBAL", "CDRSB"])
        .groupby("RID", as_index=False)
        .first()[["RID", "CDGLOBAL", "CDRSB"]]
    )

    # 5. ADAS-Cog 11 & 13
    adas = clean_special_missing_codes(load_adni_table(adni_dir, "ADAS"), ["TOTSCORE", "TOTAL13"])
    bl_adas = (
        adas.sort_values(["RID", "VISDATE"])
        .dropna(subset=["TOTAL13"])
        .groupby("RID", as_index=False)
        .first()[["RID", "TOTSCORE", "TOTAL13"]]
        .rename(columns={"TOTSCORE": "ADAS11", "TOTAL13": "ADAS13"})
    )

    # 6. FAQ
    faq = clean_special_missing_codes(load_adni_table(adni_dir, "FAQ"), ["FAQTOTAL"])
    bl_faq = (
        faq.sort_values(["RID", "VISDATE"])
        .dropna(subset=["FAQTOTAL"])
        .groupby("RID", as_index=False)
        .first()[["RID", "FAQTOTAL"]]
    )

    # 7. Điểm nhận thức tổng hợp đồng hiệu chỉnh ADSP-PHC (PHC_Visit == 1)
    cogn = load_adni_table(adni_dir, "ADSP_PHC_COGN")
    bl_cogn = (
        cogn[cogn["PHC_Visit"] == 1][["RID", "PHC_MEM", "PHC_EXF", "PHC_LAN", "PHC_VSP"]]
        .copy()
        .rename(columns={
            "PHC_MEM": "Composite_Memory",
            "PHC_EXF": "Composite_Executive",
            "PHC_LAN": "Composite_Language",
            "PHC_VSP": "Composite_Visuospatial",
        })
    )

    # 8. Chỉ số hình thái não MRI FreeSurfer hiệu chỉnh ComBat (PHC_Visit == 1)
    fs = load_adni_table(adni_dir, "ADSP_PHC_T1_FS")
    bl_fs = fs[fs["PHC_Visit"] == 1].copy()
    mri_cols = [
        "RID",
        "Left_Hippocampus_combat", "Right_Hippocampus_combat",
        "Left_Lateral_Ventricle_combat", "Right_Lateral_Ventricle_combat",
        "BrainSegVol_combat", "BrainSegVol_to_eTIV_combat",
        "lh_entorhinal_thickness_combat", "rh_entorhinal_thickness_combat",
    ]
    avail_mri_cols = [c for c in mri_cols if c in bl_fs.columns]
    bl_fs_sub = bl_fs[avail_mri_cols].copy()
    bl_fs_sub["Hippocampus_Total"] = (
        bl_fs_sub["Left_Hippocampus_combat"] + bl_fs_sub["Right_Hippocampus_combat"]
    )
    bl_fs_sub["Ventricles_Total"] = (
        bl_fs_sub["Left_Lateral_Ventricle_combat"] + bl_fs_sub["Right_Lateral_Ventricle_combat"]
    )
    bl_fs_sub["Entorhinal_Thickness_Avg"] = (
        bl_fs_sub["lh_entorhinal_thickness_combat"] + bl_fs_sub["rh_entorhinal_thickness_combat"]
    ) / 2.0

    # Left-join tuần tự theo khóa duy nhất RID
    df = bl_demodx.merge(apoe_sub[["RID", "GENOTYPE", "APOE4_Count"]], on="RID", how="left")
    df = df.merge(bl_mmse, on="RID", how="left")
    df = df.merge(bl_cdr, on="RID", how="left")
    df = df.merge(bl_adas, on="RID", how="left")
    df = df.merge(bl_faq, on="RID", how="left")
    df = df.merge(bl_cogn, on="RID", how="left")
    df = df.merge(bl_fs_sub, on="RID", how="left")
    df["Sex_Label"] = df["Sex"].map({1: "Male", 2: "Female"}).fillna("Unknown")

    assert df["RID"].is_unique, "Phát hiện RID trùng lặp trong cohort baseline!"

    out_dir = os.path.dirname(os.path.abspath(out_csv))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    df.to_csv(out_csv, index=False)

    sha256_hex = hashlib.sha256(open(out_csv, "rb").read()).hexdigest()
    print("=" * 72)
    print(f"✓ Đã tạo thành công cohort baseline: {out_csv}")
    print(f"  Kích thước : {df.shape[0]} bệnh nhân (RID duy nhất) × {df.shape[1]} cột")
    print(f"  Phân bố lớp: {df['Diagnosis'].value_counts().to_dict()}")
    print(f"  SHA-256    : {sha256_hex}")
    print("=" * 72)
    return df


def build_raw_multiscale_eda_cohort(adni_dir: str, out_csv: str = "adni_eda/adni_raw_cognitive_missing_cohort.csv") -> pd.DataFrame:
    """
    (Tùy chọn) Ghép thêm PTDEMOG, MOCA và NEUROBAT (tổng cộng 10 bảng lâm sàng/hình ảnh)
    để tái tạo bảng phân tích EDA 3 tầng khuyết dữ liệu (MoCA 56.27%, Digit Span 77.59%, Boston Naming 52.40%).
    """
    demodx = load_adni_table(adni_dir, "ADSP_PHC_DEMODX")
    bl = demodx[(demodx["PHC_Visit"] == 1) & (demodx["PHC_Diagnosis"].isin([1, 2, 3]))].copy()
    bl["Diagnosis"] = bl["PHC_Diagnosis"].map({1: "CN", 2: "MCI", 3: "AD"})
    keep = [c for c in ["RID", "PTID", "ORIGPROT", "Diagnosis", "PHC_Age_Diagnosis", "PHC_Sex", "PHC_Education", "PHC_Ethnicity", "PHC_Race", "EXAMDATE"] if c in bl.columns]
    bl = bl[keep].rename(columns={
        "PHC_Age_Diagnosis": "Age", "PHC_Sex": "Sex", "PHC_Education": "Education",
        "PHC_Ethnicity": "Ethnicity", "PHC_Race": "Race", "EXAMDATE": "ExamDate"
    })

    ptdemog = load_adni_table(adni_dir, "PTDEMOG")
    pt_sub = ptdemog.sort_values(["RID", "VISDATE"]).dropna(subset=["PTMARRY"]).groupby("RID", as_index=False).first()[["RID", "PTMARRY"]].rename(columns={"PTMARRY": "Marital_Status"})

    moca = clean_special_missing_codes(load_adni_table(adni_dir, "MOCA"), ["MOCA"])
    bl_moca = moca.sort_values(["RID", "VISDATE"]).dropna(subset=["MOCA"]).groupby("RID", as_index=False).first()[["RID", "MOCA"]].rename(columns={"MOCA": "MOCA_Total"})

    nb_raw_cols = ["LIMMTOTAL", "LDELTOTAL", "TRAASCOR", "TRABSCOR", "BNTTOTAL", "DIGITSCOR", "CLOCKSCOR"]
    nb = clean_special_missing_codes(load_adni_table(adni_dir, "NEUROBAT"), nb_raw_cols)
    nb_sub = nb.sort_values(["RID", "VISDATE"]).groupby("RID", as_index=False).first()[["RID"] + nb_raw_cols]

    raw_df = bl.merge(pt_sub, on="RID", how="left").merge(bl_moca, on="RID", how="left").merge(nb_sub, on="RID", how="left")
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    raw_df.to_csv(out_csv, index=False)
    print(f"✓ Đã xuất bảng EDA mở rộng (kèm MOCA, NEUROBAT, PTDEMOG): {out_csv} ({raw_df.shape})")
    return raw_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tạo file adni_eda/adni_baseline_cn_mci_ad.csv từ các bảng gốc ADNIMERGE2.")
    parser.add_argument(
        "--adni-dir",
        required=True,
        help="Thư mục chứa các file .rda hoặc .csv của gói ADNIMERGE2 (vd: ADNIMERGE2/data)",
    )
    parser.add_argument(
        "--out-csv",
        default=DEFAULT_OUT_CSV,
        help=f"Đường dẫn file CSV đầu ra (mặc định: {DEFAULT_OUT_CSV})",
    )
    parser.add_argument(
        "--export-raw-eda",
        action="store_true",
        help="Xuất thêm bảng EDA mở rộng ghép PTDEMOG, MOCA, NEUROBAT",
    )
    args = parser.parse_args()

    build_baseline_cohort(args.adni_dir, args.out_csv)
    if args.export_raw_eda:
        eda_out = os.path.join(os.path.dirname(args.out_csv) or "adni_eda", "adni_raw_cognitive_missing_cohort.csv")
        build_raw_multiscale_eda_cohort(args.adni_dir, eda_out)
