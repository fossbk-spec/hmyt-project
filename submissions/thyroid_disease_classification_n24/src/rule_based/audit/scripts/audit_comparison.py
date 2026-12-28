import os
import pandas as pd
import numpy as np
from parse_allhypo import get_allhypo_datasets, CONTINUOUS_COLS, BINARY_COLS

HYPO_COLUMNS = [
    "diagnosis", "age", "sex", "on_thyroxine", "query_on_thyroxine",
    "on_antithyroid_medication", "thyroid_surgery", "query_hypothyroid",
    "query_hyperthyroid", "pregnant", "sick", "tumor", "lithium", "goitre",
    "TSH_measured", "TSH", "T3_measured", "T3", "TT4_measured", "TT4",
    "T4U_measured", "T4U", "FTI_measured", "FTI", "TBG_measured", "TBG"
]

def load_hypothyroid_raw():
    path = 'rule_based/audit/raw/hypothyroid.data'
    records = []
    with open(path, 'r', encoding='latin1') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(',')]
            if len(parts) == 26:
                records.append(parts)
    df = pd.DataFrame(records, columns=HYPO_COLUMNS)
    
    # Ép kiểu
    for c in ["age", "TSH", "T3", "TT4", "T4U", "FTI", "TBG"]:
        df[c] = pd.to_numeric(df[c].replace('?', np.nan), errors='coerce')
    for c in ["TSH_measured", "T3_measured", "TT4_measured", "T4U_measured", "FTI_measured", "TBG_measured"]:
        df[c] = df[c].map({'y': 't', 'n': 'f', 't': 't', 'f': 'f'}).fillna(df[c])
    return df

def generate_dataset_comparison():
    df_allhypo_train, df_allhypo_test = get_allhypo_datasets()
    df_allhypo = pd.concat([df_allhypo_train, df_allhypo_test], ignore_index=True)
    df_hypo = load_hypothyroid_raw()
    
    comparison_data = [
        {"Tieu_chi": "Nguon_goc_du_lieu", "Hypothyroid_Reference": "Garvan Institute / Ross Quinlan (UCI 1986)", "Allhypo_Project": "Garvan Institute / Ross Quinlan (UCI 1987)"},
        {"Tieu_chi": "So_ban_ghi_tong_cong", "Hypothyroid_Reference": str(len(df_hypo)), "Allhypo_Project": str(len(df_allhypo)) + " (Train: 2800, Test: 972)"},
        {"Tieu_chi": "Phan_hoach_Train_Test", "Hypothyroid_Reference": "Khong co file test doc lap (chi co .data)", "Allhypo_Project": "Chia san 2800 train (allhypo.data) va 972 test (allhypo.test)"},
        {"Tieu_chi": "So_thuoc_tinh_dac_trung", "Hypothyroid_Reference": "25 thuoc tinh (1 cot nhan o dau)", "Allhypo_Project": "29 thuoc tinh (1 cot nhan/ID o cuoi)"},
        {"Tieu_chi": "He_thong_nhan_benh", "Hypothyroid_Reference": "2 lop: hypothyroid (151), negative (3012)", "Allhypo_Project": "4 lop: negative (3481), compensated (194), primary (95), secondary (2)"},
        {"Tieu_chi": "Vi_tri_cot_nhan", "Hypothyroid_Reference": "Cot dau tien (Column 0)", "Allhypo_Project": "Cot cuoi cung (Column 29), dinh dang <class>.|<id>"},
        {"Tieu_chi": "Cac_thuoc_tinh_rieng", "Hypothyroid_Reference": "Khong co I131, hypopituitary, psych, referral_source", "Allhypo_Project": "Co bo sung: I131_treatment, hypopituitary, psych, referral_source"},
        {"Tieu_chi": "Ky_hieu_co_do_luong", "Hypothyroid_Reference": "y (yes) / n (no)", "Allhypo_Project": "t (true) / f (false)"},
        {"Tieu_chi": "Ky_hieu_du_lieu_thieu", "Hypothyroid_Reference": "?", "Allhypo_Project": "?"},
        {"Tieu_chi": "Thuoc_tinh_FTI", "Hypothyroid_Reference": "Ghi san gia tri (trong .names la FTI := TT4 / T4U)", "Allhypo_Project": "Ghi san gia tri nguyen (kem co FTI_measured)"},
        {"Tieu_chi": "Canh_bao_UCI", "Hypothyroid_Reference": "UCI ghi ro: 'integrity is questionable' (nguy co corrupted)", "Allhypo_Project": "Tep allhypo hoan chinh, nhat quan, co phan hoach train/test"}
    ]
    df_comp = pd.DataFrame(comparison_data)
    os.makedirs('rule_based/audit/processed', exist_ok=True)
    df_comp.to_csv('rule_based/audit/processed/dataset_comparison.csv', index=False, encoding='utf-8-sig')
    print("Exported dataset_comparison.csv")
    return df_hypo, df_allhypo

def generate_feature_mapping():
    # Ánh xạ giữa 29 thuộc tính Allhypo và bộ quy tắc C5.0
    mapping_data = [
        {"Allhypo_Feature": "age", "C5_Tutorial_Feature": "age", "Required_By_9_Rules": "Khong", "Role": "Thong tin nhan khau", "Mapping_Action": "Giu nguyen"},
        {"Allhypo_Feature": "sex", "C5_Tutorial_Feature": "sex", "Required_By_9_Rules": "Khong", "Role": "Thong tin gioi tinh", "Mapping_Action": "Giu nguyen"},
        {"Allhypo_Feature": "on_thyroxine", "C5_Tutorial_Feature": "on thyroxine", "Required_By_9_Rules": "CO (Rule 3, 6)", "Role": "Dieu kien tien quyet", "Mapping_Action": "Doi ten on_thyroxine -> on thyroxine, boolean map"},
        {"Allhypo_Feature": "query_on_thyroxine", "C5_Tutorial_Feature": "query on thyroxine", "Required_By_9_Rules": "Khong", "Role": "Tien su", "Mapping_Action": "Bo qua trong Rule Engine"},
        {"Allhypo_Feature": "on_antithyroid_medication", "C5_Tutorial_Feature": "on antithyroid medication", "Required_By_9_Rules": "Khong", "Role": "Tien su", "Mapping_Action": "Bo qua trong Rule Engine"},
        {"Allhypo_Feature": "sick", "C5_Tutorial_Feature": "sick", "Required_By_9_Rules": "Khong", "Role": "Lam sang", "Mapping_Action": "Bo qua trong Rule Engine"},
        {"Allhypo_Feature": "pregnant", "C5_Tutorial_Feature": "pregnant", "Required_By_9_Rules": "Khong", "Role": "Lam sang", "Mapping_Action": "Bo qua trong Rule Engine"},
        {"Allhypo_Feature": "thyroid_surgery", "C5_Tutorial_Feature": "thyroid surgery", "Required_By_9_Rules": "CO (Rule 1, 3, 4, 9)", "Role": "Dieu kien tien quyet", "Mapping_Action": "Doi ten thyroid_surgery -> thyroid surgery, boolean map"},
        {"Allhypo_Feature": "I131_treatment", "C5_Tutorial_Feature": "I131 treatment", "Required_By_9_Rules": "Khong", "Role": "Tien su", "Mapping_Action": "Bo qua trong Rule Engine"},
        {"Allhypo_Feature": "query_hypothyroid", "C5_Tutorial_Feature": "query hypothyroid", "Required_By_9_Rules": "Khong", "Role": "Tien su", "Mapping_Action": "Bo qua trong Rule Engine"},
        {"Allhypo_Feature": "query_hyperthyroid", "C5_Tutorial_Feature": "query hyperthyroid", "Required_By_9_Rules": "Khong", "Role": "Tien su", "Mapping_Action": "Bo qua trong Rule Engine"},
        {"Allhypo_Feature": "lithium", "C5_Tutorial_Feature": "lithium", "Required_By_9_Rules": "Khong", "Role": "Tien su dung thuoc", "Mapping_Action": "Bo qua trong Rule Engine"},
        {"Allhypo_Feature": "goitre", "C5_Tutorial_Feature": "goitre", "Required_By_9_Rules": "Khong", "Role": "Trieu chung buou co", "Mapping_Action": "Bo qua trong Rule Engine"},
        {"Allhypo_Feature": "tumor", "C5_Tutorial_Feature": "tumor", "Required_By_9_Rules": "Khong", "Role": "Trieu chung u", "Mapping_Action": "Bo qua trong Rule Engine"},
        {"Allhypo_Feature": "hypopituitary", "C5_Tutorial_Feature": "hypopituitary", "Required_By_9_Rules": "Khong", "Role": "Tien su suy tuyen yen", "Mapping_Action": "Bo qua trong Rule Engine"},
        {"Allhypo_Feature": "psych", "C5_Tutorial_Feature": "psych", "Required_By_9_Rules": "Khong", "Role": "Tien su tam than", "Mapping_Action": "Bo qua trong Rule Engine"},
        {"Allhypo_Feature": "TSH_measured", "C5_Tutorial_Feature": "n/a (Tutorial loai bo)", "Required_By_9_Rules": "Khong", "Role": "Co do luong TSH", "Mapping_Action": "Dung de kiem tra tinh hop le cua TSH"},
        {"Allhypo_Feature": "TSH", "C5_Tutorial_Feature": "TSH", "Required_By_9_Rules": "CO (Rule 1, 2, 3, 4, 5, 8)", "Role": "Chi so sinh hoa cot loi", "Mapping_Action": "Giu nguyen float, kiem tra nguong 6.0 va 22.0"},
        {"Allhypo_Feature": "T3_measured", "C5_Tutorial_Feature": "n/a (Tutorial loai bo)", "Required_By_9_Rules": "Khong", "Role": "Co do luong T3", "Mapping_Action": "Dung de kiem tra tinh hop le cua T3"},
        {"Allhypo_Feature": "T3", "C5_Tutorial_Feature": "T3", "Required_By_9_Rules": "CO (Rule 4, 8)", "Role": "Chi so sinh hoa", "Mapping_Action": "Giu nguyen float, kiem tra nguong 2.3"},
        {"Allhypo_Feature": "TT4_measured", "C5_Tutorial_Feature": "n/a (Tutorial loai bo)", "Required_By_9_Rules": "Khong", "Role": "Co do luong TT4", "Mapping_Action": "Dung de kiem tra tinh hop le cua TT4"},
        {"Allhypo_Feature": "TT4", "C5_Tutorial_Feature": "TT4", "Required_By_9_Rules": "CO (Rule 1, 3, 4, 7, 8)", "Role": "Chi so sinh hoa cot loi", "Mapping_Action": "Giu nguyen float, kiem tra nguong 37.0, 61.0, 153.0"},
        {"Allhypo_Feature": "T4U_measured", "C5_Tutorial_Feature": "n/a (Tutorial loai bo)", "Required_By_9_Rules": "Khong", "Role": "Co do luong T4U", "Mapping_Action": "Dung de tinh toan FTI neu can"},
        {"Allhypo_Feature": "T4U", "C5_Tutorial_Feature": "T4U", "Required_By_9_Rules": "Khong truc tiep (tinh FTI)", "Role": "Chi so sinh hoa", "Mapping_Action": "Su dung lam mau so tinh FTI = TT4 / T4U"},
        {"Allhypo_Feature": "FTI_measured", "C5_Tutorial_Feature": "n/a (Tutorial loai bo)", "Required_By_9_Rules": "Khong", "Role": "Co do luong FTI", "Mapping_Action": "Dung de kiem tra tinh hop le cua FTI"},
        {"Allhypo_Feature": "FTI", "C5_Tutorial_Feature": "FTI (FTI := TT4 / T4U)", "Required_By_9_Rules": "CO (Rule 2, 3, 6)", "Role": "Chi so sinh hoa cot loi", "Mapping_Action": "So sanh FTI ghi san vs TT4/T4U, kiem tra nguong 65.0"},
        {"Allhypo_Feature": "TBG_measured", "C5_Tutorial_Feature": "n/a (Tutorial loai bo)", "Required_By_9_Rules": "Khong", "Role": "Co do luong TBG", "Mapping_Action": "Bo qua trong Rule Engine"},
        {"Allhypo_Feature": "TBG", "C5_Tutorial_Feature": "n/a (Tutorial loai bo)", "Required_By_9_Rules": "Khong", "Role": "Chi so sinh hoa (100% missing)", "Mapping_Action": "Bo qua trong Rule Engine"},
        {"Allhypo_Feature": "referral_source", "C5_Tutorial_Feature": "referral source", "Required_By_9_Rules": "Khong", "Role": "Nguon chuyen vien", "Mapping_Action": "Bo qua trong Rule Engine"},
        {"Allhypo_Feature": "diagnosis", "C5_Tutorial_Feature": "diagnosis", "Required_By_9_Rules": "Dich du doan (3 lop)", "Role": "Nhan benh ground truth", "Mapping_Action": "primary hypothyroid -> primary, compensated hypothyroid -> compensated, negative -> negative"}
    ]
    df_map = pd.DataFrame(mapping_data)
    df_map.to_csv('rule_based/audit/processed/feature_mapping.csv', index=False, encoding='utf-8-sig')
    print("Exported feature_mapping.csv")

def analyze_fti(df_allhypo):
    print("\n--- PHÂN TÍCH CHỈ SỐ FTI (TT4 / T4U vs RECORDED FTI) ---")
    valid_mask = df_allhypo['TT4'].notna() & df_allhypo['T4U'].notna() & (df_allhypo['T4U'] > 0) & df_allhypo['FTI'].notna()
    sub = df_allhypo[valid_mask].copy()
    sub['FTI_calc'] = sub['TT4'] / sub['T4U']
    sub['abs_diff'] = (sub['FTI'] - sub['FTI_calc']).abs()
    sub['rel_diff'] = sub['abs_diff'] / sub['FTI_calc']
    
    total_valid = len(sub)
    exact_match = (sub['abs_diff'] < 1e-4).sum()
    diff_le_1 = (sub['abs_diff'] <= 1.0).sum()
    diff_le_2 = (sub['abs_diff'] <= 2.0).sum()
    
    # Kiểm tra tác động lên ngưỡng FTI = 65.0
    # Ca 1: FTI ghi sẵn <= 65 nhưng FTI_calc > 65
    mismatch_thresh_1 = ((sub['FTI'] <= 65.0) & (sub['FTI_calc'] > 65.0)).sum()
    # Ca 2: FTI ghi sẵn > 65 nhưng FTI_calc <= 65
    mismatch_thresh_2 = ((sub['FTI'] > 65.0) & (sub['FTI_calc'] <= 65.0)).sum()
    
    print(f"Tổng số bản ghi có đủ cả TT4, T4U và FTI: {total_valid} / {len(df_allhypo)} ({total_valid/len(df_allhypo)*100:.2f}%)")
    print(f"Bản ghi khớp hoàn toàn: {exact_match} ({exact_match/total_valid*100:.2f}%)")
    print(f"Bản ghi sai lệch <= 1.0 (do làm tròn): {diff_le_1} ({diff_le_1/total_valid*100:.2f}%)")
    print(f"Bản ghi sai lệch <= 2.0: {diff_le_2} ({diff_le_2/total_valid*100:.2f}%)")
    print(f"Sai số tuyệt đối trung bình (MAE): {sub['abs_diff'].mean():.4f}")
    print(f"Sai số tuyệt đối tối đa (Max Diff): {sub['abs_diff'].max():.4f}")
    print(f"Số bản ghi đổi bên ngưỡng FTI = 65.0:")
    print(f"  - FTI_rec <= 65 nhưng FTI_calc > 65: {mismatch_thresh_1} ca")
    print(f"  - FTI_rec > 65 nhưng FTI_calc <= 65: {mismatch_thresh_2} ca")
    print(f"  - Tổng số ca ảnh hưởng ngưỡng: {mismatch_thresh_1 + mismatch_thresh_2} / {total_valid} ({(mismatch_thresh_1 + mismatch_thresh_2)/total_valid*100:.2f}%)")
    
    return {
        "total_valid": total_valid,
        "diff_le_1_pct": diff_le_1 / total_valid * 100,
        "mae": sub['abs_diff'].mean(),
        "max_diff": sub['abs_diff'].max(),
        "threshold_flips": mismatch_thresh_1 + mismatch_thresh_2
    }

def analyze_threshold_density(df_allhypo):
    print("\n--- PHÂN TÍCH MẬT ĐỘ TẠI CÁC NGƯỠNG CỦA 9 QUY TẮC ---")
    thresholds = [
        ("TSH", 6.0, 0.5),
        ("TSH", 22.0, 1.0),
        ("TT4", 37.0, 3.0),
        ("TT4", 61.0, 3.0),
        ("TT4", 153.0, 5.0),
        ("FTI", 65.0, 3.0),
        ("T3", 2.3, 0.2)
    ]
    for attr, thresh, delta in thresholds:
        valid = df_allhypo[attr].dropna()
        exact = (valid == thresh).sum()
        near = ((valid >= thresh - delta) & (valid <= thresh + delta)).sum()
        below = (valid < thresh).sum()
        above = (valid > thresh).sum()
        print(f"Thuộc tính {attr} tại ngưỡng {thresh} (±{delta}):")
        print(f"  - Đúng bằng ngưỡng: {exact}")
        print(f"  - Trong khoảng lân cận [ {thresh-delta:.1f} , {thresh+delta:.1f} ]: {near} ({near/len(valid)*100:.2f}%)")
        print(f"  - Phía dưới (< {thresh}): {below} | Phía trên (> {thresh}): {above}")

if __name__ == '__main__':
    df_hypo, df_allhypo = generate_dataset_comparison()
    generate_feature_mapping()
    fti_stats = analyze_fti(df_allhypo)
    analyze_threshold_density(df_allhypo)
    print("\nComparison and Mapping complete.")
