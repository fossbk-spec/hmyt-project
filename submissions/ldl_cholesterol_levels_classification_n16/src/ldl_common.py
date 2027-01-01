
import os
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.stats import beta as beta_dist
from sklearn.linear_model import LogisticRegression
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, VarianceThreshold, f_classif
from sklearn.impute import KNNImputer
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             cohen_kappa_score, f1_score, make_scorer, recall_score, roc_auc_score)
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
    print('Không có catboost -> bỏ qua CatBoost. Cài: pip install catboost')

try:
    from pytorch_tabnet.tab_model import TabNetClassifier
    HAS_TABNET = True
except ImportError:
    HAS_TABNET = False
    print('Không có pytorch-tabnet -> bỏ qua TabNet. Cài: pip install pytorch-tabnet')

warnings.filterwarnings('ignore')

# =====================================================================
# CẤU HÌNH CƠ BẢN & HẰNG SỐ CHỌN LỌC ĐẶC TRƯNG
# =====================================================================
DEFAULT_DATA_DIR = os.environ.get('LDL_DATA_DIR', 'data/raw')
USE_VIF = True
USE_EMBEDDED = True
RANDOM_STATE = 42
MAX_MISSING_RATIO = 0.4
CORR_THRESHOLD = 0.85
VIF_THRESHOLD = 10.0
K_BEST = 15
EMBEDDED_THRESHOLD = '0.5*mean'

STAGE_INFO = {
    'missing': ('Missing-ratio filter', f'thiếu >= {MAX_MISSING_RATIO:.0%} trong dữ liệu huấn luyện'),
    'var': ('VarianceThreshold', 'cột hằng số (phương sai = 0)'),
    'corr': ('Correlation filter', f'|r| > {CORR_THRESHOLD} với một đặc trưng đứng trước'),
    'vif': ('VIF filter', f'VIF > {VIF_THRESHOLD}'),
    'kbest': ('SelectKBest (ANOVA F)', f'không nằm trong top {K_BEST} điểm F'),
    'embedded': ('Embedded (RF importance)', f'độ quan trọng < {EMBEDDED_THRESHOLD}'),
}
SEL_KEYS = ['missing', 'var', 'corr', 'vif', 'kbest', 'embedded']
TRANSFORM_KEYS = ['missing', 'scaler', 'imputer', 'var', 'corr', 'vif', 'kbest', 'embedded']

CUT_POINTS = [100, 130, 160, 190]
CLASS_NAMES = ['Optimal', 'Near optimal', 'Borderline high', 'High', 'Very high']
CUT_LABELS = ['< 100 mg/dL', '100 - 129 mg/dL', '130 - 159 mg/dL', '160 - 189 mg/dL', '>= 190 mg/dL']
N_CLASSES = 5

XPT_FILES = ['DEMO_L', 'BMX_L', 'TRIGLY_L', 'TCHOL_L', 'HDL_L',
             'SMQ_L', 'PAQ_L', 'SLQ_L', 'BPXO_L', 'BIOPRO_L']

TC_PREFIX = ('LBXTC', 'LBDTC', 'LBXSCH', 'LBDSCH')
HDL_PREFIX = ('LBDHDD', 'LBDHDI')
TG_PREFIX = ('LBXTLG', 'LBDTLG', 'LBXSTR', 'LBDSTR')

SCENARIOS = {
    'A': {'desc': 'Đầy đủ (Lipid + Non-invasive)', 'drop_prefixes': ()},
    'B': {'desc': 'Non-invasive + TC/HDL (không TG)', 'drop_prefixes': TG_PREFIX},
    'C': {'desc': 'Chỉ Non-invasive (không lipid)', 'drop_prefixes': TC_PREFIX + HDL_PREFIX + TG_PREFIX},
}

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
    'PAD790Q': 'Vigorous activity (frequency, check codebook)',
    'SMQ020': 'Smoked >= 100 cigarettes in life',
}


# =====================================================================
# CÁC THÀNH PHẦN TÙY CHỈNH CỦA PIPELINE
# =====================================================================
class MissingColumnFilter(BaseEstimator, TransformerMixin):
    def __init__(self, max_ratio=0.4):
        self.max_ratio = max_ratio

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.mask_ = np.isnan(X).mean(axis=0) < self.max_ratio
        return self

    def get_support(self):
        return self.mask_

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

    def get_support(self):
        return self.mask_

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

    def get_support(self):
        return self.mask_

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

    def get_support(self):
        return self.mask_

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.mask_]


class TabNetWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, max_epochs=40, batch_size=128, lr=2e-2, patience=10,
                 val_frac=0.1, random_state=42):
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
        X_tr, X_va, y_tr, y_va = train_test_split(
            X, y, test_size=self.val_frac, random_state=self.random_state, stratify=y)
        self.model_ = TabNetClassifier(
            verbose=0, seed=self.random_state, optimizer_params=dict(lr=self.lr))
        self.model_.fit(X_train=X_tr, y_train=y_tr, eval_set=[(X_va, y_va)],
                        max_epochs=self.max_epochs, batch_size=self.batch_size,
                        patience=self.patience)
        return self

    def predict(self, X):
        return self.model_.predict(np.asarray(X, dtype=np.float32))

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, dtype=np.float32))


class CatBoostWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, iterations=500, learning_rate=0.05, depth=6, random_state=42,
                 auto_class_weights=None):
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
            thread_count=1, allow_writing_files=False,
            auto_class_weights=self.auto_class_weights)
        self.model_.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=int))
        return self

    def predict(self, X):
        return np.asarray(self.model_.predict(np.asarray(X, dtype=float))).ravel().astype(int)

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, dtype=float))


# =====================================================================
# ĐỌC DỮ LIỆU + LÀM SẠCH + NHÃN
# =====================================================================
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
    trace.append({'step': 'Lọc hàng: có LDL, tuổi >= 18, BMI 10-90',
                  'n_rows': df.shape[0], 'n_cols': df.shape[1]})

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
        if col.startswith('LBDLD'):
            drop_cols.append(col)
        elif col.startswith('WT'):
            drop_cols.append(col)
        elif col.endswith('LC') or (col.startswith(('BMI', 'BMD')) and col != 'BMXBMI'):
            drop_cols.append(col)
        elif col.endswith('SI'):
            drop_cols.append(col)
    if not use_biopro:
        drop_cols += biopro_cols
    drop_cols = [c for c in set(drop_cols) if c in df.columns]
    X = df.drop(columns=drop_cols)
    trace.append({'step': f'Loại biến theo miền ({len(drop_cols)} cột bị bỏ)',
                  'n_rows': X.shape[0], 'n_cols': X.shape[1]})
    X = X.select_dtypes(include=[np.number])
    trace.append({'step': 'Giữ cột số', 'n_rows': X.shape[0], 'n_cols': X.shape[1]})

    if 'RIDRETH3' in X.columns:
        X = pd.get_dummies(X, columns=['RIDRETH3'], prefix='RACE', dtype=float)
    X = X.drop(columns=['RIDRETH1'], errors='ignore')
    trace.append({'step': 'One-hot RIDRETH3, bỏ RIDRETH1', 'n_rows': X.shape[0], 'n_cols': X.shape[1]})
    if 'LBXTLG' in X.columns:
        X['LBXTLG_log'] = np.log1p(X['LBXTLG'])
    trace.append({'step': 'Thêm LBXTLG_log (số đặc trưng đầu vào cuối cùng)',
                  'n_rows': X.shape[0], 'n_cols': X.shape[1]})

    leaked = [c for c in X.columns if c.startswith('LBDLD')]
    assert not leaked, f'Còn biến LDL trong đặc trưng: {leaked}'
    return Dataset(df_clean=df, X_all=X, y=y, weights=weights, trace=trace)


def scenario_columns(columns, sc_key):
    if sc_key not in SCENARIOS:
        raise ValueError(f"Kịch bản không hợp lệ: {sc_key}")
    sc = SCENARIOS[sc_key]
    cols = list(columns)
    pre = sc['drop_prefixes']
    return [c for c in cols if not (pre and c.startswith(pre))]


def split_data(ds, test_size=0.2, seed=RANDOM_STATE):
    return train_test_split(ds.X_all, ds.y, test_size=test_size, random_state=seed, stratify=ds.y)


def smote_k(y_train):
    min_class_fold = int(pd.Series(y_train).value_counts().min() * 0.8)
    return int(max(1, min(5, min_class_fold - 1)))


# =====================================================================
# PIPELINE + MÔ HÌNH
# =====================================================================
def selection_steps(use_vif=USE_VIF, use_embedded=USE_EMBEDDED, use_corr=True, use_kbest=True):
    steps = [
        ('missing', MissingColumnFilter(MAX_MISSING_RATIO)),
        ('scaler', StandardScaler()),
        ('imputer', KNNImputer(n_neighbors=5)),
        ('var', VarianceThreshold(threshold=0.0)),
    ]
    if use_corr:
        steps.append(('corr', CorrelationFilter(CORR_THRESHOLD)))
    if use_vif:
        steps.append(('vif', VIFFilter(VIF_THRESHOLD)))
    if use_kbest:
        steps.append(('kbest', SafeSelectKBest(K_BEST)))
    if use_embedded:
        steps.append(('embedded', SelectFromModel(
            RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
            threshold=EMBEDDED_THRESHOLD)))
    return steps


def build_pipeline(clf, k_neighbors=5, imbalance='smote', **sel_kwargs):
    steps = selection_steps(**sel_kwargs)
    if imbalance == 'smote':
        steps.append(('smote', SMOTE(random_state=RANDOM_STATE, k_neighbors=k_neighbors)))
    steps.append(('clf', clf))
    return ImbPipeline(steps)


def make_models(class_weight=None, include=None, skip_tabnet=False):
    cw = class_weight
    models = {
        'Logistic Regression': LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, class_weight=cw),
        'Random Forest': RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1, class_weight=cw),
        'XGBoost': XGBClassifier(random_state=RANDOM_STATE, eval_metric='mlogloss', n_jobs=1),
    }
    if HAS_CATBOOST:
        models['CatBoost'] = CatBoostWrapper(
            random_state=RANDOM_STATE, auto_class_weights='Balanced' if cw else None)
    models['MLP'] = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300,
                                  early_stopping=True, random_state=RANDOM_STATE)
    if HAS_TABNET and not skip_tabnet:
        models['TabNet'] = TabNetWrapper(max_epochs=40, batch_size=128, random_state=RANDOM_STATE)
    if include:
        models = {k: v for k, v in models.items() if k in include}
    return models


# =====================================================================
# TINH CHỈNH SIÊU THAM SỐ (RandomizedSearchCV, chỉ trên tập train)
# =====================================================================
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import RandomizedSearchCV

PARAM_SPACES = {
    'Logistic Regression': {'clf__C': loguniform(1e-3, 1e2)},
    'Random Forest': {'clf__n_estimators': randint(100, 600),
                      'clf__max_depth': [None, 5, 10, 20],
                      'clf__min_samples_leaf': randint(1, 10),
                      'clf__max_features': ['sqrt', 'log2', None]},
    'XGBoost': {'clf__n_estimators': randint(100, 600),
                'clf__max_depth': randint(2, 8),
                'clf__learning_rate': loguniform(0.01, 0.3),
                'clf__subsample': uniform(0.6, 0.4),
                'clf__colsample_bytree': uniform(0.6, 0.4)},
    'CatBoost': {'clf__iterations': randint(200, 800),
                 'clf__depth': randint(3, 9),
                 'clf__learning_rate': loguniform(0.01, 0.3)},
    'MLP': {'clf__hidden_layer_sizes': [(32,), (64,), (64, 32), (128, 64), (128, 64, 32)],
            'clf__alpha': loguniform(1e-5, 1e-2),
            'clf__learning_rate_init': loguniform(1e-4, 1e-2)},
    'TabNet': {'clf__lr': loguniform(5e-3, 5e-2),
               'clf__batch_size': [64, 128, 256]},
}
N_ITER = {'TabNet': 5}          # TabNet chậm -> thử ít tổ hợp hơn


def tune_model(name, clf, X_train, y_train, k_neighbors, n_iter=20, cv_folds=3, scoring='f1_macro'):
    """Tìm siêu tham số tốt nhất bằng CV trên tập train (tập test KHÔNG tham gia).
    Tìm trên TOÀN BỘ pipeline (chọn đặc trưng + SMOTE + mô hình) nên mỗi fold fit lại mọi bước.
    Trả về mô hình (chưa fit) đã gắn siêu tham số tốt nhất."""
    space = PARAM_SPACES.get(name)
    if not space:
        return clf
    search = RandomizedSearchCV(
        build_pipeline(clone(clf), k_neighbors=k_neighbors), space,
        n_iter=N_ITER.get(name, n_iter), scoring=scoring,
        cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE),
        random_state=RANDOM_STATE, n_jobs=1, refit=False)
    search.fit(X_train, y_train)
    best = {k.replace('clf__', ''): v for k, v in search.best_params_.items()}
    print(f"  [tuning {name}] CV {scoring} tốt nhất = {search.best_score_:.4f} | {best}")
    return clone(clf).set_params(**best)


# =====================================================================
# BÁO CÁO CHỌN LỌC ĐẶC TRƯNG
# =====================================================================
def trace_selection(pipe, input_names):
    current = np.array(input_names)
    dropped, log = [], []
    before_kbest = before_emb = None
    for key in SEL_KEYS:
        if key not in pipe.named_steps:
            continue
        mask = np.asarray(pipe.named_steps[key].get_support(), dtype=bool)
        if len(mask) != len(current):
            raise ValueError(f'Bước {key}: số cột không khớp ({len(mask)} vs {len(current)})')
        label, reason = STAGE_INFO[key]
        for f in current[~mask]:
            dropped.append({'feature': f, 'status': 'dropped', 'stage': label, 'reason': reason})
        log.append({'stage': label, 'features_in': len(current),
                    'features_out': int(mask.sum()), 'removed': int((~mask).sum())})
        if key == 'kbest':
            before_kbest = current.copy()
        if key == 'embedded':
            before_emb = current.copy()
        current = current[mask]
    return current, dropped, log, before_kbest, before_emb


def describe(f):
    if f.startswith('RACE_'):
        return 'Race/ethnicity indicator'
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
    kept_reason = f'qua mọi bộ lọc: top {K_BEST} điểm F' + (
        f' và độ quan trọng RF >= {EMBEDDED_THRESHOLD}' if 'embedded' in fs.named_steps else '')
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
        p = Pipeline(selection_steps()).fit(X.iloc[tr], y.iloc[tr])
        for f in trace_selection(p, X.columns)[0]:
            counts[f] = counts.get(f, 0) + 1
    return pd.Series(counts, name=f'số fold được chọn (/{n_splits})').sort_values(ascending=False)


def transform_through_selection(pipe, X):
    Z = np.asarray(X, dtype=float)
    for key in TRANSFORM_KEYS:
        if key in pipe.named_steps:
            Z = pipe.named_steps[key].transform(Z)
    return Z


# =====================================================================
# CHỈ SỐ ĐÁNH GIÁ, KHOẢNG TIN CẬY, KIỂM ĐỊNH
# =====================================================================
def qwk(yt, yp):
    return cohen_kappa_score(yt, yp, weights='quadratic')


qwk_scorer = make_scorer(cohen_kappa_score, weights='quadratic')


def macro_f1(yt, yp):
    return f1_score(yt, yp, average='macro')


def ordinal_metrics(y_true, y_pred):
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    return {'within_1_class': float(np.mean(np.abs(yt - yp) <= 1)),
            'MAE_class': float(np.mean(np.abs(yt - yp))),
            'QWK': float(qwk(yt, yp))}


def clopper_pearson(k, n, alpha=0.05):
    if n == 0:
        return np.nan, np.nan
    lo = 0.0 if k == 0 else beta_dist.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta_dist.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def per_class_recall(y_true, y_pred, n_classes=N_CLASSES, class_names=CLASS_NAMES):
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    rows = []
    for c in range(n_classes):
        n = int((yt == c).sum())
        k = int(((yt == c) & (yp == c)).sum())
        lo, hi = clopper_pearson(k, n)
        rows.append({'class': c, 'name': class_names[c] if class_names else c, 'n_true': n,
                     'n_correct': k, 'recall': k / n if n else np.nan, 'CI95_lo': lo, 'CI95_hi': hi})
    return pd.DataFrame(rows)


def stratified_bootstrap_indices(y, n_boot=2000, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    groups = [np.where(y == c)[0] for c in np.unique(y)]
    return np.stack([np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
                     for _ in range(n_boot)])


def bootstrap_ci(y_true, y_pred, idx, fn=macro_f1):
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    vals = np.array([fn(yt[i], yp[i]) for i in idx])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_bootstrap_diff(y_true, pred_a, pred_b, idx, fn=macro_f1):
    yt, pa, pb = np.asarray(y_true), np.asarray(pred_a), np.asarray(pred_b)
    d = np.array([fn(yt[i], pa[i]) - fn(yt[i], pb[i]) for i in idx])
    return float(fn(yt, pa) - fn(yt, pb)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def brier_multiclass(y_true, proba, n_classes=N_CLASSES):
    onehot = np.eye(n_classes)[np.asarray(y_true)]
    return float(np.mean(np.sum((np.asarray(proba) - onehot) ** 2, axis=1)))


def auc_ovr(y_true, proba, n_classes=N_CLASSES):
    try:
        return float(roc_auc_score(y_true, proba, multi_class='ovr', average='macro',
                                   labels=list(range(n_classes))))
    except ValueError:
        return np.nan

def macro_sensitivity(y_true, y_pred, n_classes=N_CLASSES):
    """Sensitivity (recall) trung bình 5 lớp, mỗi lớp OvR."""
    return float(recall_score(y_true, y_pred, labels=list(range(n_classes)), average='macro', zero_division=0))


def macro_specificity(y_true, y_pred, n_classes=N_CLASSES):
    """Specificity trung bình 5 lớp: với lớp k, TN / (TN + FP) khi coi k là dương tính."""
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    spec = []
    for k in range(n_classes):
        neg = yt != k
        if neg.sum():
            spec.append(float(((yp != k) & neg).sum() / neg.sum()))
    return float(np.mean(spec))


def pr_auc_ovr(y_true, proba, n_classes=N_CLASSES):
    """PR-AUC (average precision) OvR, trung bình macro 5 lớp."""
    Y = np.eye(n_classes)[np.asarray(y_true).astype(int)]
    return float(average_precision_score(Y, np.asarray(proba), average='macro'))

def mcnemar_exact(y_true, pred_a, pred_b):
    from scipy.stats import binomtest
    yt = np.asarray(y_true)
    a_ok, b_ok = np.asarray(pred_a) == yt, np.asarray(pred_b) == yt
    b = int((a_ok & ~b_ok).sum())
    c = int((~a_ok & b_ok).sum())
    if b + c == 0:
        return b, c, 1.0
    return b, c, float(binomtest(min(b, c), b + c, 0.5).pvalue)


def holm_adjust(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def corrected_resampled_ttest(diffs, n_train, n_test):
    from scipy.stats import t as t_dist
    d = np.asarray(diffs, dtype=float)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1.0 / k + n_test / n_train) * var)
    return float(t), float(2 * t_dist.sf(abs(t), df=k - 1))


def subgroup_table(y_true, y_pred, groups):
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    g = np.asarray(groups)
    rows = []
    for val in pd.unique(g[~pd.isna(g)]):
        m = g == val
        hi = m & (yt >= 3)
        rows.append({'group': val, 'n': int(m.sum()),
                     'accuracy': accuracy_score(yt[m], yp[m]),
                     'macro_F1': f1_score(yt[m], yp[m], average='macro'),
                     'n_High+': int(hi.sum()),
                     'recall_High+(pred>=3)': float((yp[hi] >= 3).mean()) if hi.sum() else np.nan,
                     'under_prediction_rate': float((yp[m] < yt[m]).mean())})
    return pd.DataFrame(rows)


def metrics_from_preds(y_true, y_pred, proba=None, sample_weight=None):
    out = {
        'Test accuracy': accuracy_score(y_true, y_pred),
        'Test macro-F1': macro_f1(y_true, y_pred),
        'Test weighted-F1': f1_score(y_true, y_pred, average='weighted'),
        'Test balanced-acc': balanced_accuracy_score(y_true, y_pred),
    }
    om = ordinal_metrics(y_true, y_pred)
    out['Test QWK'] = om['QWK']
    out['within_1_class'] = om['within_1_class']
    out['MAE_class'] = om['MAE_class']
    out['Sensitivity (macro)'] = macro_sensitivity(y_true, y_pred)
    out['Specificity (macro)'] = macro_specificity(y_true, y_pred)
    pc = per_class_recall(y_true, y_pred)
    out['Recall (Very High)'] = float(pc.loc[4, 'recall'])
    out['F1 (Very High)'] = float(f1_score(y_true, y_pred, labels=[4], average=None, zero_division=0)[0])
    if proba is not None:
        out['AUC OvR'] = auc_ovr(y_true, proba)
        out['PR-AUC OvR'] = pr_auc_ovr(y_true, proba)
        out['Brier'] = brier_multiclass(y_true, proba)
    if sample_weight is not None:
        out['Weighted macro-F1 (survey)'] = f1_score(y_true, y_pred, average='macro', sample_weight=sample_weight)
        out['Weighted accuracy (survey)'] = accuracy_score(y_true, y_pred, sample_weight=sample_weight)
    return out


def evaluate_model(name, clf, X_train, y_train, X_test, y_test, cv, k_neighbors,
                   boot_idx=None, imbalance='smote', do_cv=True, sample_weight=None, verbose=True):
    pipe = build_pipeline(clone(clf), k_neighbors=k_neighbors, imbalance=imbalance)
    row = {'Model': name}
    if do_cv:
        cvr = cross_validate(pipe, X_train, y_train, cv=cv, n_jobs=1,
                             scoring={'f1_macro': 'f1_macro', 'f1_weighted': 'f1_weighted', 'qwk': qwk_scorer})
        row.update({'CV macro-F1': cvr['test_f1_macro'].mean(), 'CV macro-F1 SD': cvr['test_f1_macro'].std(),
                    'CV weighted-F1': cvr['test_f1_weighted'].mean(),
                    'CV QWK': cvr['test_qwk'].mean(), 'CV QWK SD': cvr['test_qwk'].std()})
    pipe.fit(X_train, y_train)
    y_pred = np.asarray(pipe.predict(X_test)).ravel()
    proba = pipe.predict_proba(X_test) if hasattr(pipe, 'predict_proba') else None
    row.update(metrics_from_preds(y_test, y_pred, proba, sample_weight))
    if boot_idx is not None:
        row['macro-F1 CI95_lo'], row['macro-F1 CI95_hi'] = bootstrap_ci(y_test, y_pred, boot_idx, macro_f1)
        row['QWK CI95_lo'], row['QWK CI95_hi'] = bootstrap_ci(y_test, y_pred, boot_idx, qwk)
        row['Acc CI95_lo'], row['Acc CI95_hi'] = bootstrap_ci(y_test, y_pred, boot_idx, accuracy_score)
        for col, fn in [('Sensitivity', macro_sensitivity), ('Specificity', macro_specificity)]:
            row[f'{col} CI95_lo'], row[f'{col} CI95_hi'] = bootstrap_ci(y_test, y_pred, boot_idx, fn)
        if proba is not None:
            for col, fn in [('AUC OvR', auc_ovr), ('PR-AUC OvR', pr_auc_ovr), ('Brier', brier_multiclass)]:
                row[f'{col} CI95_lo'], row[f'{col} CI95_hi'] = bootstrap_ci(y_test, proba, boot_idx, fn)
    if verbose:
        cvtxt = f"CV macro-F1 {row['CV macro-F1']:.4f} ± {row['CV macro-F1 SD']:.4f} | " if do_cv else ''
        print(f"  [{name}] {cvtxt}Test acc {row['Test accuracy']:.4f} | macro-F1 {row['Test macro-F1']:.4f}"
              f" | QWK {row['Test QWK']:.4f}")
    return row, y_pred, proba, pipe

def add_bootstrap_cols(row, y_true, y_pred, boot_idx):
    """Thêm CI95 bootstrap cho macro-F1, QWK, Accuracy vào một dòng kết quả."""
    row['macro-F1 CI95_lo'], row['macro-F1 CI95_hi'] = bootstrap_ci(y_true, y_pred, boot_idx, macro_f1)
    row['QWK CI95_lo'], row['QWK CI95_hi'] = bootstrap_ci(y_true, y_pred, boot_idx, qwk)
    row['Acc CI95_lo'], row['Acc CI95_hi'] = bootstrap_ci(y_true, y_pred, boot_idx, accuracy_score)
    return row


# =====================================================================
# HIỂN THỊ TRỰC TIẾP (INLINE) - bảng, ma trận nhầm lẫn
# =====================================================================
def show_table(df, title=None, gradient_cols=None, na_rep='—'):
    """Notebook: hiện bảng (NaN -> '—'); terminal: in chữ. Không ghi file."""
    import sys
    if title:
        print(f"\n{title}")
    if 'ipykernel' in sys.modules:
        from IPython.display import display
        try:
            sty = df.style.format(precision=4, na_rep=na_rep).hide(axis='index')
            if gradient_cols:
                sty = sty.background_gradient(subset=gradient_cols, cmap='RdYlGn_r', vmin=0, vmax=1)
            display(sty)
        except Exception:
            display(df.round(4))
    else:
        print(df.round(4).to_string(index=False))


def md_image(path, alt=None):
    """In dòng ảnh Markdown (đường dẫn tương đối, dấu /) để dán thẳng vào báo cáo:
    ![alt](figures/ten_anh.png)"""
    import os
    rel = os.path.relpath(path).replace(os.sep, '/')
    alt = alt or os.path.splitext(os.path.basename(path))[0]
    line = f"![{alt}]({rel})"
    print(f"  {line}")
    return line


def show_fig(fig=None, save_path=None, dpi=150, alt=None):
    """Lưu hình (nếu có save_path) rồi hiện ngay trong output và đóng."""
    import os
    import sys
    import matplotlib
    import matplotlib.pyplot as plt
    fig = fig if fig is not None else plt.gcf()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        md_image(save_path, alt)
    if 'ipykernel' in sys.modules and 'agg' in matplotlib.get_backend().lower():
        from IPython.display import display
        display(fig)
    else:
        plt.show()
    plt.close(fig)


def show_confusion_grid(y_true, preds, title=None, ncols=3, save_path=None):
    """Vẽ ma trận nhầm lẫn của nhiều mô hình thành một lưới hình, hiện trực tiếp (và lưu nếu có save_path).
    preds: dict {tên mô hình: nhãn dự đoán}."""
    import math
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
    names = list(preds)
    ncols = max(1, min(ncols, len(names)))
    nrows = math.ceil(len(names) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 5.4 * nrows), squeeze=False)
    axes = axes.ravel()
    for ax, name in zip(axes, names):
        cm = confusion_matrix(y_true, preds[name], labels=list(range(N_CLASSES)))
        ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES).plot(
            ax=ax, cmap='Blues', values_format='d', xticks_rotation=25, colorbar=False)
        ax.set_title(name, fontsize=11, fontweight='bold')
    for ax in axes[len(names):]:
        ax.axis('off')
    if title:
        fig.suptitle(title, fontsize=13, fontweight='bold')
    fig.tight_layout()
    show_fig(fig, save_path=save_path)
