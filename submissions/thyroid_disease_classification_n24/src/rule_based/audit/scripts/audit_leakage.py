import os
import hashlib
import pandas as pd
import numpy as np
from parse_allhypo import get_allhypo_datasets
from audit_comparison import load_hypothyroid_raw

# Các thuộc tính lâm sàng chung giữa Hypothyroid và Allhypo
COMMON_FEATURES = [
    "age", "sex", "on_thyroxine", "query_on_thyroxine", "on_antithyroid_medication",
    "sick", "pregnant", "thyroid_surgery", "query_hypothyroid", "query_hyperthyroid",
    "lithium", "goitre", "tumor", "TSH", "T3", "TT4", "T4U", "FTI"
]

def normalize_val(val):
    if pd.isna(val) or val == '?' or val is None or str(val).strip() == '':
        return '?'
    try:
        f = float(val)
        return f"{f:.2f}"
    except (ValueError, TypeError):
        return str(val).strip().lower()

def compute_row_fingerprint(row, feature_cols):
    norm_vals = [normalize_val(row[col]) for col in feature_cols]
    fingerprint_str = "|".join(norm_vals)
    return hashlib.sha256(fingerprint_str.encode('utf-8')).hexdigest()

def run_leakage_audit():
    print("--- KIỂM TRA TRÙNG LẶP VÀ DATA LEAKAGE ---")
    df_train, df_test = get_allhypo_datasets()
    df_hypo = load_hypothyroid_raw()
    
    # 1. Tính fingerprint cho Allhypo Train, Allhypo Test, và Hypothyroid
    df_train['fp'] = df_train.apply(lambda r: compute_row_fingerprint(r, COMMON_FEATURES), axis=1)
    df_test['fp'] = df_test.apply(lambda r: compute_row_fingerprint(r, COMMON_FEATURES), axis=1)
    df_hypo['fp'] = df_hypo.apply(lambda r: compute_row_fingerprint(r, COMMON_FEATURES), axis=1)
    
    # Thêm cột nguồn gốc
    df_train['source_split'] = 'allhypo_train'
    df_test['source_split'] = 'allhypo_test'
    df_hypo['source_split'] = 'hypothyroid_uci'
    
    print(f"Tổng số bản ghi Allhypo Train: {len(df_train)}, số fingerprint duy nhất: {df_train['fp'].nunique()}")
    print(f"Tổng số bản ghi Allhypo Test: {len(df_test)}, số fingerprint duy nhất: {df_test['fp'].nunique()}")
    print(f"Tổng số bản ghi Hypothyroid UCI: {len(df_hypo)}, số fingerprint duy nhất: {df_hypo['fp'].nunique()}")
    
    # 2. Kiểm tra trùng lặp Train vs Test trong Allhypo
    train_fps = set(df_train['fp'])
    test_fps = set(df_test['fp'])
    leak_fps = train_fps.intersection(test_fps)
    
    print(f"\n[Allhypo Train vs Test Leakage]")
    print(f"Số fingerprint xuất hiện ở cả Train và Test: {len(leak_fps)}")
    
    leak_train_records = df_train[df_train['fp'].isin(leak_fps)]
    leak_test_records = df_test[df_test['fp'].isin(leak_fps)]
    print(f"Số dòng Train bị ảnh hưởng: {len(leak_train_records)} ({len(leak_train_records)/len(df_train)*100:.2f}%)")
    print(f"Số dòng Test bị ảnh hưởng: {len(leak_test_records)} ({len(leak_test_records)/len(df_test)*100:.2f}%)")
    
    # 3. Phân loại Exact Matches vs Ambiguous Matches giữa Train và Test
    exact_matches = []
    ambiguous_matches = []
    
    for fp in leak_fps:
        sub_train = df_train[df_train['fp'] == fp]
        sub_test = df_test[df_test['fp'] == fp]
        
        train_labels = set(sub_train['diagnosis'])
        test_labels = set(sub_test['diagnosis'])
        
        for _, tr in sub_train.iterrows():
            for _, te in sub_test.iterrows():
                match_info = {
                    "fingerprint": fp,
                    "train_patient_id": tr.get("patient_id"),
                    "train_diagnosis": tr["diagnosis"],
                    "test_patient_id": te.get("patient_id"),
                    "test_diagnosis": te["diagnosis"],
                    "age": tr["age"],
                    "sex": tr["sex"],
                    "TSH": tr["TSH"],
                    "TT4": tr["TT4"],
                    "FTI": tr["FTI"]
                }
                if tr["diagnosis"] == te["diagnosis"]:
                    exact_matches.append(match_info)
                else:
                    ambiguous_matches.append(match_info)
                    
    df_exact = pd.DataFrame(exact_matches)
    df_ambig = pd.DataFrame(ambiguous_matches)
    
    os.makedirs('rule_based/audit/processed', exist_ok=True)
    df_exact.to_csv('rule_based/audit/processed/exact_matches.csv', index=False, encoding='utf-8-sig')
    df_ambig.to_csv('rule_based/audit/processed/ambiguous_matches.csv', index=False, encoding='utf-8-sig')
    print(f"Số cặp khớp hoàn toàn (Exact Matches - cùng nhãn): {len(df_exact)}")
    print(f"Số cặp bất đồng nhãn (Ambiguous Matches - khác nhãn): {len(df_ambig)}")
    
    # 4. Kiểm tra Overlap với Hypothyroid UCI (3163 bản ghi)
    hypo_fps = set(df_hypo['fp'])
    all_allhypo_fps = train_fps.union(test_fps)
    hypo_overlap_fps = all_allhypo_fps.intersection(hypo_fps)
    print(f"\n[Allhypo vs Hypothyroid UCI Overlap]")
    print(f"Số fingerprint trùng lặp giữa Allhypo và Hypothyroid UCI: {len(hypo_overlap_fps)}")
    
    # 5. Xuất Overlap Matrix
    matrix_data = [
        {"Dataset_Pair": "Allhypo_Train vs Allhypo_Test", "Overlap_Fingerprints": len(leak_fps), "Affected_Rows_Set1": len(leak_train_records), "Affected_Rows_Set2": len(leak_test_records), "Risk_Assessment": "Data Leakage truc tiep giua train va test"},
        {"Dataset_Pair": "Allhypo_Train vs Hypothyroid_UCI", "Overlap_Fingerprints": len(train_fps.intersection(hypo_fps)), "Affected_Rows_Set1": len(df_train[df_train['fp'].isin(hypo_fps)]), "Affected_Rows_Set2": len(df_hypo[df_hypo['fp'].isin(train_fps)]), "Risk_Assessment": "Trung lap voi bo du lieu cu 1986"},
        {"Dataset_Pair": "Allhypo_Test vs Hypothyroid_UCI", "Overlap_Fingerprints": len(test_fps.intersection(hypo_fps)), "Affected_Rows_Set1": len(df_test[df_test['fp'].isin(hypo_fps)]), "Affected_Rows_Set2": len(df_hypo[df_hypo['fp'].isin(test_fps)]), "Risk_Assessment": "Test set chua cac ca trung voi du lieu sinh luat goc"}
    ]
    df_matrix = pd.DataFrame(matrix_data)
    df_matrix.to_csv('rule_based/audit/processed/overlap_matrix.csv', index=False, encoding='utf-8-sig')
    print("Exported overlap_matrix.csv")
    
    # 6. Đề xuất Exclusion Candidates (danh sách bản ghi nên loại trừ khi đánh giá độc lập)
    exclusion_candidates = []
    # Đề xuất loại các bản ghi trong Allhypo Test nếu đã xuất hiện trong Allhypo Train hoặc trong Hypothyroid UCI
    for _, te in df_test.iterrows():
        reasons = []
        if te['fp'] in train_fps:
            reasons.append("Leakage: Xuất hiện trong Allhypo Train")
        if te['fp'] in hypo_fps:
            reasons.append("Historical Overlap: Xuất hiện trong Hypothyroid UCI")
        if reasons:
            exclusion_candidates.append({
                "patient_id": te.get("patient_id"),
                "dataset": "allhypo.test",
                "diagnosis": te["diagnosis"],
                "fingerprint": te["fp"],
                "exclusion_reason": "; ".join(reasons)
            })
            
    df_excl = pd.DataFrame(exclusion_candidates)
    df_excl.to_csv('rule_based/audit/processed/exclusion_candidates.csv', index=False, encoding='utf-8-sig')
    print(f"Exported exclusion_candidates.csv: {len(df_excl)} bản ghi trong Test set được đề xuất loại trừ")

if __name__ == '__main__':
    run_leakage_audit()
