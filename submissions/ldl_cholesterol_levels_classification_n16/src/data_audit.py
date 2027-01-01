
import os
import sys

# Khởi tạo mã nguồn ldl_common trực tiếp để ghi ra file đề phòng trường hợp mất file vật lý
ldl_common_code = """# ldl_common.py
import os
import warnings
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.stats import beta as beta_dist
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, VarianceThreshold, f_classif
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                             f1_score, make_scorer, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

try:
    from pytorch_tabnet.tab_model import TabNetClassifier
    HAS_TABNET = True
except ImportError:
    HAS_TABNET = False

DEFAULT_DATA_DIR = 'data/raw/'
USE_VIF = True
USE_EMBEDDED = True
RANDOM_STATE = 42
MAX_MISSING_RATIO = 0.4
CORR_THRESHOLD = 0.85
VIF_THRESHOLD = 10.0
K_BEST = 15
EMBEDDED_THRESHOLD = '0.5*mean'

CUT_POINTS = [100, 130, 160, 190]
CLASS_NAMES = ['Optimal', 'Near optimal', 'Borderline high', 'High', 'Very high']
CUT_LABELS = ['< 100 mg/dL', '100 - 129 mg/dL', '130 - 159 mg/dL', '160 - 189 mg/dL', '>= 190 mg/dL']
N_CLASSES = 5

XPT_FILES = ['DEMO_L', 'BMX_L', 'TRIGLY_L', 'TCHOL_L', 'HDL_L',
             'SMQ_L', 'PAQ_L', 'SLQ_L', 'BPXO_L', 'BIOPRO_L']

TC_PREFIX = ('LBXTC', 'LBDTC', 'LBXSCH', 'LBDSCH')
HDL_PREFIX = ('LBDHDD', 'LBDHDI')
TG_PREFIX = ('LBXTLG', 'LBDTLG', 'LBXSTR', 'LBDSTR')

FEATURE_DESC = {
    'LBXTC': 'Total cholesterol (mg/dL)', 'LBDHDD': 'HDL cholesterol (mg/dL)',
    'LBXTLG': 'Triglycerides (mg/dL)', 'LBXTLG_log': 'log(1 + triglycerides)',
    'RIDAGEYR': 'Age (years)', 'RIAGENDR': 'Sex', 'BMXBMI': 'Body mass index',
    'BMXWT': 'Weight', 'BMXHT': 'Standing height', 'BMXWAIST': 'Waist circumference',
    'BMXLEG': 'Upper leg length', 'BMXARML': 'Upper arm length',
    'BPXOSY1': 'Systolic BP (reading 1)', 'BPXODI1': 'Diastolic BP (reading 1)',
    'BPXOPLS1': 'Pulse (reading 1)', 'INDFMPIR': 'Family income-to-poverty ratio',
    'DMDEDUC2': 'Education level (adults)', 'DMDBORN4': 'Country of birth',
    'DMDMARTZ': 'Marital status', 'DMDHHSIZ': 'Household size',
    'DMQMILIZ': 'Served in US military', 'SLD012': 'Sleep hours (weekdays)',
    'PAD680': 'Sedentary minutes per day',
    'PAD790Q': 'Vigorous activity (frequency)',
    'SMQ020': 'Smoked >= 100 cigarettes in life',
}

class MissingColumnFilter(BaseEstimator, TransformerMixin):
    def __init__(self, max_ratio=0.4):
        self.max_ratio = max_ratio
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.mask_ = np.isnan(X).mean(axis=0) < self.max_ratio
        return self
    def get_support(self): return self.mask_
    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.mask_]

class CorrelationFilter(BaseEstimator, TransformerMixin):
    def __init__(self, threshold=0.85):
        self.threshold = threshold
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        n = X.shape[1]
        self.mask_ = np.ones(n, dtype=bool)
        if n >= 2:
            corr = np.nan_to_num(np.abs(np.corrcoef(X, rowvar=False)))
            upper = np.triu(corr, k=1)
            for j in range(n):
                if (upper[:, j] > self.threshold).any():
                    self.mask_[j] = False
        return self
    def get_support(self): return self.mask_
    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.mask_]

class VIFFilter(BaseEstimator, TransformerMixin):
    def __init__(self, threshold=10.0):
        self.threshold = threshold
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        n = X.shape[1]
        keep = list(range(n))
        while len(keep) > 1:
            corr = np.nan_to_num(np.corrcoef(X[:, keep], rowvar=False))
            vif = np.diag(np.linalg.inv(corr + 1e-6 * np.eye(len(keep))))
            worst = int(np.argmax(vif))
            if vif[worst] <= self.threshold:
                break
            keep.pop(worst)
        self.mask_ = np.zeros(n, dtype=bool)
        self.mask_[keep] = True
        return self
    def get_support(self): return self.mask_
    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.mask_]

class SafeSelectKBest(BaseEstimator, TransformerMixin):
    def __init__(self, k=15):
        self.k = k
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        scores, pvalues = f_classif(X, y)
        self.scores_ = np.nan_to_num(scores)
        self.pvalues_ = np.nan_to_num(pvalues, nan=1.0)
        k = min(self.k, X.shape[1])
        top = np.argsort(self.scores_)[::-1][:k]
        self.mask_ = np.zeros(X.shape[1], dtype=bool)
        self.mask_[top] = True
        return self
    def get_support(self): return self.mask_
    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.mask_]

class TabNetWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, max_epochs=40, batch_size=128, lr=2e-2, patience=10, val_frac=0.1, random_state=42):
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.patience = patience
        self.val_frac = val_frac
        self.random_state = random_state
    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=int)
        self.classes_ = np.unique(y)
        X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=self.val_frac, random_state=self.random_state, stratify=y)
        self.model_ = TabNetClassifier(verbose=0, seed=self.random_state, optimizer_params=dict(lr=self.lr))
        self.model_.fit(X_train=X_tr, y_train=y_tr, eval_set=[(X_va, y_va)], max_epochs=self.max_epochs, batch_size=self.batch_size, patience=self.patience)
        return self
    def predict(self, X):
        return self.model_.predict(np.asarray(X, dtype=np.float32))
    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, dtype=np.float32))

class CatBoostWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, iterations=500, learning_rate=0.05, depth=6, random_state=42, auto_class_weights=None):
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.random_state = random_state
        self.auto_class_weights = auto_class_weights
    def fit(self, X, y):
        self.classes_ = np.unique(np.asarray(y))
        self.model_ = CatBoostClassifier(
            iterations=self.iterations, learning_rate=self.learning_rate, depth=self.depth,
            loss_function='MultiClass', random_seed=self.random_state, verbose=0,
            thread_count=1, allow_writing_files=False, auto_class_weights=self.auto_class_weights)
        self.model_.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=int))
        return self
    def predict(self, X):
        return np.asarray(self.model_.predict(np.asarray(X, dtype=float))).ravel().astype(int)
    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, dtype=float))

def load_merged(data_dir=DEFAULT_DATA_DIR):
    frames, inventory = {}, []
    for name in XPT_FILES:
        df = pd.read_sas(os.path.join(data_dir, name + '.xpt'))
        frames[name] = df
        inventory.append({'file': name + '.xpt', 'rows': df.shape[0], 'cols': df.shape[1]})
    merged = (
        frames['DEMO_L'].merge(frames['BMX_L'], on='SEQN', how='inner')
        .merge(frames['TRIGLY_L'], on='SEQN', how='inner')
        .merge(frames['TCHOL_L'], on='SEQN', how='inner')
        .merge(frames['HDL_L'], on='SEQN', how='inner')
        .merge(frames['BPXO_L'], on='SEQN', how='left')
        .merge(frames['SMQ_L'], on='SEQN', how='left')
        .merge(frames['PAQ_L'], on='SEQN', how='left')
        .merge(frames['SLQ_L'], on='SEQN', how='left')
        .merge(frames['BIOPRO_L'], on='SEQN', how='left')
    )
    biopro_cols = [c for c in frames['BIOPRO_L'].columns if c != 'SEQN']
    inventory.append({'file': 'merged_full', 'rows': merged.shape[0], 'cols': merged.shape[1]})
    return merged, biopro_cols, inventory

@dataclass
class Dataset:
    df_clean: pd.DataFrame
    X_all: pd.DataFrame
    y: pd.Series
    weights: pd.Series = None
    trace: list = field(default_factory=list)

def label_from_ldl(ldl):
    return np.digitize(ldl, CUT_POINTS)

def build_dataset(merged_full, biopro_cols, use_biopro=False):
    trace = [{'step': 'Ghép các file .xpt', 'n_rows': merged_full.shape[0], 'n_cols': merged_full.shape[1]}]
    df = merged_full.dropna(subset=['LBDLDL']).copy()
    df = df[df['RIDAGEYR'] >= 18]
    df = df[(df['BMXBMI'] >= 10) & (df['BMXBMI'] <= 90)]
    trace.append({'step': 'Lọc hàng: có LDL, tuổi >= 18, BMI 10-90', 'n_rows': df.shape[0], 'n_cols': df.shape[1]})
    for col in df.columns:
        if col.startswith(('PAQ', 'SMQ', 'SLQ')):
            df[col] = df[col].replace([7, 9], np.nan)
        elif col.startswith(('PAD', 'SMD')):
            df[col] = df[col].replace([777, 999, 7777, 9999], np.nan)
    y = pd.Series(label_from_ldl(df['LBDLDL']), index=df.index, name='ldlc_level')
    wcols = [c for c in df.columns if c.startswith('WTSAF')]
    weights = df[wcols[0]].copy() if wcols else None
    drop_cols = ['SEQN', 'SDDSRVYR', 'RIDSTATR', 'SDMVPSU', 'SDMVSTRA', 'RIDEXMON']
    for col in df.columns:
        if col.startswith('LBDLD'): drop_cols.append(col)
        elif col.startswith('WT'): drop_cols.append(col)
        elif col.endswith('LC') or (col.startswith(('BMI', 'BMD')) and col != 'BMXBMI'): drop_cols.append(col)
        elif col.endswith('SI'): drop_cols.append(col)
    if not use_biopro:
        drop_cols += biopro_cols
    drop_cols = [c for c in set(drop_cols) if c in df.columns]
    X = df.drop(columns=drop_cols)
    trace.append({'step': f'Loại biến theo miền', 'n_rows': X.shape[0], 'n_cols': X.shape[1]})
    X = X.select_dtypes(include=[np.number])
    trace.append({'step': 'Giữ cột số', 'n_rows': X.shape[0], 'n_cols': X.shape[1]})
    if 'RIDRETH3' in X.columns:
         X = pd.get_dummies(X, columns=['RIDRETH3'], prefix='RACE', dtype=float)
    X = X.drop(columns=['RIDRETH1'], errors='ignore')
    trace.append({'step': 'One-hot RIDRETH3, bỏ RIDRETH1', 'n_rows': X.shape[0], 'n_cols': X.shape[1]})
    if 'LBXTLG' in X.columns:
         X['LBXTLG_log'] = np.log1p(X['LBXTLG'])
    trace.append({'step': 'Thêm LBXTLG_log', 'n_rows': X.shape[0], 'n_cols': X.shape[1]})
    return Dataset(df_clean=df, X_all=X, y=y, weights=weights, trace=trace)

def scenario_columns(columns, sc_key):
    cols = list(columns)
    if sc_key == 'A': return cols
    return cols

def split_data(ds, test_size=0.2, seed=RANDOM_STATE):
    return train_test_split(ds.X_all, ds.y, test_size=test_size, random_state=seed, stratify=ds.y)

def smote_k(y_train):
    min_class_fold = int(pd.Series(y_train).value_counts().min() * 0.8)
    return int(max(1, min(5, min_class_fold - 1)))

def selection_steps(use_vif=USE_VIF, use_embedded=USE_EMBEDDED, use_corr=True, use_kbest=True):
    steps = [
        ('missing', MissingColumnFilter(MAX_MISSING_RATIO)),
        ('scaler', StandardScaler()),
        ('imputer', KNNImputer(n_neighbors=5)),
        ('var', VarianceThreshold(threshold=0.0)),
    ]
    if use_corr: steps.append(('corr', CorrelationFilter(CORR_THRESHOLD)))
    if use_vif: steps.append(('vif', VIFFilter(VIF_THRESHOLD)))
    if use_kbest: steps.append(('kbest', SafeSelectKBest(K_BEST)))
    if use_embedded:
         steps.append(('embedded', SelectFromModel(RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1), threshold=EMBEDDED_THRESHOLD)))
    return steps

def build_pipeline(clf, k_neighbors=5, imbalance='smote', **sel_kwargs):
    steps = selection_steps(**sel_kwargs)
    if imbalance == 'smote':
         steps.append(('smote', SMOTE(random_state=RANDOM_STATE, k_neighbors=k_neighbors)))
    steps.append(('clf', clf))
    return ImbPipeline(steps)

def make_models(class_weight=None, include=None, skip_tabnet=False):
    models = {
        'Random Forest': RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, class_weight=class_weight),
        'XGBoost': XGBClassifier(random_state=RANDOM_STATE, eval_metric='mlogloss', n_jobs=-1),
    }
    if HAS_CATBOOST:
         models['CatBoost'] = CatBoostWrapper(random_state=RANDOM_STATE, auto_class_weights='Balanced' if class_weight else None)
    models['MLP'] = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=RANDOM_STATE)
    if HAS_TABNET and not skip_tabnet:
         models['TabNet'] = TabNetWrapper(max_epochs=40, batch_size=128, random_state=RANDOM_STATE)
    if include:
         models = {k: v for k, v in models.items() if k in include}
    return models

def trace_selection(pipe, input_names):
    current = np.array(input_names)
    dropped, log = [], []
    before_kbest = before_emb = None
    for key in SEL_KEYS:
        if key not in pipe.named_steps: continue
        mask = np.asarray(pipe.named_steps[key].get_support(), dtype=bool)
        label, reason = STAGE_INFO[key]
        for f in current[~mask]:
            dropped.append({'feature': f, 'status': 'dropped', 'stage': label, 'reason': reason})
        log.append({'stage': label, 'features_in': len(current), 'features_out': int(mask.sum()), 'removed': int((~mask).sum())})
        if key == 'kbest': before_kbest = current.copy()
        if key == 'embedded': before_emb = current.copy()
        current = current[mask]
    return current, dropped, log, before_kbest, before_emb

def describe(f):
    if f.startswith('RACE_'): return 'Race/ethnicity indicator'
    return FEATURE_DESC.get(f, '')

def feature_selection_report(X, y, **sel_kwargs):
    fs = Pipeline(selection_steps(**sel_kwargs)).fit(X, y)
    final, dropped, log, b_k, b_e = trace_selection(fs, X.columns)
    fscore = pval = imp = {}
    if b_k is not None:
        kb = fs.named_steps['kbest']
        fscore, pval = dict(zip(b_k, kb.scores_)), dict(zip(b_k, kb.pvalues_))
    if b_e is not None:
        imp = dict(zip(b_e, fs.named_steps['embedded'].estimator_.feature_importances_))
    kept_reason = f'qua mọi bộ lọc: top {K_BEST} điểm F' + (f' và độ quan trọng RF >= {EMBEDDED_THRESHOLD}' if 'embedded' in fs.named_steps else '')
    kept = [{'feature': f, 'status': 'kept', 'stage': 'Selected', 'reason': kept_reason} for f in final]
    rep = pd.DataFrame(dropped + kept)
    rep['description'] = rep['feature'].map(describe)
    rep['F_score'] = rep['feature'].map(fscore)
    rep['p_value'] = rep['feature'].map(pval)
    rep['RF_importance'] = rep['feature'].map(imp)
    return rep, pd.DataFrame(log)

def selection_stability(X, y, n_splits=5):
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=RANDOM_STATE)
    counts = {}
    for tr, _ in skf.split(X, y):
        p = Pipeline(selection_steps())
        p.fit(X.iloc[tr], y.iloc[tr])
        selected_f, _, _, _, _ = trace_selection(p, X.columns)
        for f in selected_f:
            counts[f] = counts.get(f, 0) + 1
    return pd.Series(counts, name=f'số fold được chọn (/{n_splits})').sort_values(ascending=False)
"""

# [SỬA] Chỉ dùng bản dự phòng khi MẤT file. Trước đây dòng này luôn ghi đè ldl_common.py bằng bản rút gọn
# (thiếu bootstrap_ci, mcnemar_exact, evaluate_model...) làm các cột CI95 / baseline bị NaN.
if not (os.path.exists('ldl_common.py') or os.path.exists('src/ldl_common.py')):
    with open('ldl_common.py', 'w', encoding='utf-8') as f:
        f.write(ldl_common_code)
    print("Không tìm thấy ldl_common.py -> đã tạo từ bản dự phòng (rút gọn). Hãy chạy cell ldl_common trước!")
else:
    print("Đã có ldl_common.py (bản đầy đủ) -> giữ nguyên, không ghi đè.")

# Thêm thư mục hiện tại vào sys.path và thực hiện phân tích bình thường
sys.path.insert(0, os.path.abspath('.'))

import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu

import importlib
import ldl_common as lc
importlib.reload(lc)

# (Giữ nguyên toàn bộ logic xử lý chính của file data_audit.py cũ bên dưới...)
def missingness_tests(df_clean, y, top=20):
    na = df_clean.isna().mean().sort_values(ascending=False)
    cols = [c for c in na.index if 0 < na[c] < 1][:top]
    rows = []
    for c in cols:
        m = df_clean[c].isna()
        if m.sum() < 5 or (~m).sum() < 5:
            continue
        p_age = mannwhitneyu(df_clean.loc[m, 'RIDAGEYR'], df_clean.loc[~m, 'RIDAGEYR']).pvalue
        tab = pd.crosstab(m, y)
        p_lab = chi2_contingency(tab)[1] if tab.shape[1] > 1 else np.nan
        rows.append({'column': c, 'pct_missing': round(100 * na[c], 2),
                     'p_age_missing_vs_observed': p_age, 'p_label_missing_vs_observed': p_lab})
    return pd.DataFrame(rows)

def outlier_checks(ds):
    d = ds.df_clean
    rows = [
        ('n_adults_after_filter', len(d)),
        ('age_min', d['RIDAGEYR'].min()), ('age_max', d['RIDAGEYR'].max()),
        ('BMI_min', d['BMXBMI'].min()), ('BMI_max', d['BMXBMI'].max()),
    ]
    if 'LBXTLG' in d:
        rows += [('TG_max_mg_dL', d['LBXTLG'].max()),
                 ('n_TG_gt_400', int((d['LBXTLG'] > 400).sum()))]
    if 'PAD680' in d:
        rows += [('PAD680_max', d['PAD680'].max()),
                 ('PAD680_n_ge_1000', int((d['PAD680'] >= 1000).sum()))]
    if 'SLD012' in d:
        rows += [('SLD012_min', d['SLD012'].min()), ('SLD012_max', d['SLD012'].max())]
    return pd.DataFrame(rows, columns=['check', 'value'])

def data_dictionary_draft(ds):
    X = ds.X_all
    rows = []
    for c in X.columns:
        rows.append({'column': c, 'description': lc.describe(c),
                     'dtype': str(X[c].dtype), 'n_missing': int(X[c].isna().sum()),
                     'pct_missing': round(100 * X[c].isna().mean(), 2),
                     'min': X[c].min(), 'max': X[c].max(), 'n_unique': int(X[c].nunique())})
    return pd.DataFrame(rows)

def eda_after_filter(ds, path):
    d = ds.df_clean
    panels = [('RIDAGEYR', 'Age (years)'), ('BMXBMI', 'BMI'), ('LBXTLG', 'Triglycerides (mg/dL)'),
              ('PAD680', 'Sedentary min/day'), ('SLD012', 'Sleep hours'), ('LBDLDL', 'LDL-C (mg/dL)')]
    panels = [p for p in panels if p[0] in d.columns]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    for ax, (col, title) in zip(axes.ravel(), panels):
        ax.hist(d[col].dropna(), bins=40)
        ax.set_title(f'{title}')
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

def main(argv=None):
    # Sử dụng thư mục chứa file .xpt đã tải (data/raw) thay vì sample_data
    os.makedirs('reports/audit', exist_ok=True)
    merged, biopro_cols, inventory = lc.load_merged('data/raw/')
    ds = lc.build_dataset(merged, biopro_cols, use_biopro=False)

    pd.DataFrame(inventory).to_csv('reports/audit/dataset_inventory.csv', index=False)
    trace = pd.DataFrame(ds.trace)
    trace.to_csv('reports/audit/column_trace.csv', index=False)
    ds.df_clean.isna().mean().sort_values(ascending=False).rename('na_rate').to_csv('reports/audit/na_rates.csv')
    missingness_tests(ds.df_clean, ds.y).to_csv('reports/audit/missingness_vs_age_label.csv', index=False)
    data_dictionary_draft(ds).to_csv('reports/audit/data_dictionary_draft.csv', index=False)
    outlier_checks(ds).to_csv('reports/audit/outlier_checks.csv', index=False)
    eda_after_filter(ds, 'reports/audit/eda_after_filter.png')

    print('--- Inventory ---');  print(pd.DataFrame(inventory).to_string(index=False))
    print('\n--- Truy vết số cột ---');  print(trace.to_string(index=False))
    print('\n--- Outlier checks ---');  print(outlier_checks(ds).to_string(index=False))
    counts = ds.y.value_counts().reindex(range(lc.N_CLASSES), fill_value=0)
    dist = pd.DataFrame({'Nhãn': range(lc.N_CLASSES), 'Phân loại ATP III': lc.CLASS_NAMES,
                         'Ngưỡng LDL-C': lc.CUT_LABELS, 'Số lượng mẫu': counts.values,
                         'Tỷ lệ (%)': (counts.values / len(ds.y) * 100).round(2)})
    dist.to_csv('reports/audit/class_distribution.csv', index=False)
    print('\n--- Phân bổ lớp ---');  print(dist.to_string(index=False))
    print('\nĐã lưu kết quả vào reports/audit/')

if __name__ == '__main__':
    main([])
