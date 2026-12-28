import os
import hashlib
import pandas as pd
import numpy as np

ALLHYPO_COLUMNS = [
    "age", "sex", "on_thyroxine", "query_on_thyroxine", "on_antithyroid_medication",
    "sick", "pregnant", "thyroid_surgery", "I131_treatment", "query_hypothyroid",
    "query_hyperthyroid", "lithium", "goitre", "tumor", "hypopituitary",
    "psych", "TSH_measured", "TSH", "T3_measured", "T3",
    "TT4_measured", "TT4", "T4U_measured", "T4U", "FTI_measured",
    "FTI", "TBG_measured", "TBG", "referral_source", "diagnosis_raw"
]

CONTINUOUS_COLS = ["age", "TSH", "T3", "TT4", "T4U", "FTI", "TBG"]
BINARY_COLS = [
    "on_thyroxine", "query_on_thyroxine", "on_antithyroid_medication",
    "sick", "pregnant", "thyroid_surgery", "I131_treatment", "query_hypothyroid",
    "query_hyperthyroid", "lithium", "goitre", "tumor", "hypopituitary",
    "psych", "TSH_measured", "T3_measured", "TT4_measured", "T4U_measured",
    "FTI_measured", "TBG_measured"
]

def compute_file_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def load_allhypo_file(filepath):
    records = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            parts = line.split(',')
            if len(parts) != 30:
                raise ValueError(f"Dòng {line_idx+1} trong {filepath} có {len(parts)} trường thay vì 30")
            
            raw_diag = parts[-1]
            if '.|' in raw_diag:
                diag, patient_id = raw_diag.split('.|', 1)
            else:
                diag = raw_diag.rstrip('.')
                patient_id = None
            
            row = parts[:-1] + [diag.strip(), patient_id.strip() if patient_id else None]
            records.append(row)
            
    cols = ALLHYPO_COLUMNS[:-1] + ["diagnosis", "patient_id"]
    df = pd.DataFrame(records, columns=cols)
    
    # Ép kiểu dữ liệu
    for col in CONTINUOUS_COLS:
        df[col] = pd.to_numeric(df[col].replace('?', np.nan), errors='coerce')
        
    for col in BINARY_COLS:
        df[col] = df[col].map({'t': 't', 'f': 'f', 'y': 't', 'n': 'f'}).fillna(df[col])
        
    return df

def get_allhypo_datasets():
    data_path = 'data/allhypo.data'
    test_path = 'data/allhypo.test'
    df_train = load_allhypo_file(data_path)
    df_test = load_allhypo_file(test_path)
    return df_train, df_test

if __name__ == '__main__':
    print("Testing parse_allhypo.py...")
    train, test = get_allhypo_datasets()
    print(f"Train shape: {train.shape}, classes: {dict(train['diagnosis'].value_counts())}")
    print(f"Test shape: {test.shape}, classes: {dict(test['diagnosis'].value_counts())}")
    print("Allhypo parsing successful.")
