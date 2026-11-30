"""
Milestone 3 – Module: Full Ablation Studies & Proposed Model Benchmark
======================================================================
Thực hiện 4 thí nghiệm bóc tách (Ablation Studies) và đánh giá mô hình đề xuất:
1. Ablation 1: So sánh chiến lược xử lý dữ liệu khuyết (Complete Case vs Mean vs KNN vs MICE vs missForest vs Native).
2. Ablation 2: Bóc tách từng khối đặc trưng đa phương thức (Demo -> +Cognitive -> +APOE -> +MRI).
3. Ablation 3: Đánh giá vai trò của biến chỉ báo khuyết theo giao thức (Protocol Missing Indicators).
4. Ablation 4: Đánh giá kỹ thuật cân bằng lớp (Uniform vs Balanced weights).
5. Proposed Benchmark: LightGBM, XGBoost, Random Forest, Stacking/Voting Ensemble.
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report, f1_score, roc_auc_score,
    balanced_accuracy_score, confusion_matrix,
    ConfusionMatrixDisplay, roc_curve, auc, precision_recall_fscore_support
)
from sklearn.preprocessing import label_binarize

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from m2_feature_selection import FEATURE_BLOCKS, TARGET_COL, ID_COL
from m3_models import (
    build_m3_pipeline, get_classifier, build_m3_preprocessor,
    SEED
)
from m3_tracking import ExperimentTracker

CLASSES = ["CN", "MCI", "AD"]

def compute_all_metrics(y_true, y_pred, y_prob, pipe_classes=None, classes=CLASSES):
    """Tính toán toàn diện các độ đo y tế và phân loại."""
    macro_f1 = f1_score(y_true, y_pred, average="macro", labels=classes)
    bal_acc  = balanced_accuracy_score(y_true, y_pred)
    
    # Sắp xếp lại cột xác suất theo CLASSES: CN, MCI, AD
    if pipe_classes is not None:
        col_order = [list(pipe_classes).index(c) for c in classes]
        y_prob_ordered = y_prob[:, col_order]
    else:
        y_prob_ordered = y_prob

    y_bin = label_binarize(y_true, classes=classes)
    auc_ovr = roc_auc_score(y_bin, y_prob_ordered, multi_class="ovr", average="macro")
    
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    per_class = {}
    for i, cls in enumerate(classes):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1_c = 2 * (prec * sens) / (prec + sens) if (prec + sens) > 0 else 0.0
        per_class[cls] = {
            "sensitivity": round(sens, 4),
            "specificity": round(spec, 4),
            "precision": round(prec, 4),
            "f1": round(f1_c, 4)
        }
        
    return {
        "macro_f1": round(macro_f1, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "roc_auc_ovr": round(auc_ovr, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist()
    }


def run_ablation_imputation(df_train, df_val, num_cols, cat_cols, tracker=None):
    """
    Ablation 1: So sánh các chiến lược Imputation (với cùng classifier là LightGBM balanced)
    - Complete Case Analysis (Drop NaN)
    - Mean
    - KNN-5
    - MICE (BayesianRidge)
    - missForest (ExtraTreesRegressor)
    - Native NaN Routing (LightGBM default split)
    """
    print("\n" + "="*70)
    print("▶ ABLATION 1: SO SÁNH CÁC PHƯƠNG PHÁP XỬ LÝ DỮ LIỆU KHUYẾT")
    print("="*70)
    
    y_train = df_train[TARGET_COL]
    y_val   = df_val[TARGET_COL]
    all_cols = num_cols + cat_cols
    
    strategies = ["complete_case", "mean", "knn", "mice", "missforest", "native"]
    records = []
    
    for idx, strat in enumerate(strategies):
        print(f"  --> Đang chạy: Imputation = {strat.upper()}...")
        if strat == "complete_case":
            # Bỏ toàn bộ hàng có NaN ở cả train và val
            tr_sub = df_train[all_cols + [TARGET_COL]].dropna()
            va_sub = df_val[all_cols + [TARGET_COL]].dropna()
            print(f"      [Complete Case] Mẫu giảm: Train {len(df_train)} -> {len(tr_sub)}, Val {len(df_val)} -> {len(va_sub)}")
            pipe = build_m3_pipeline(
                model_name="lightgbm", imputer_strategy="mean",
                numeric_cols=num_cols, categorical_cols=cat_cols, balanced=True
            )
            pipe.fit(tr_sub[all_cols], tr_sub[TARGET_COL])
            y_pred = pipe.predict(va_sub[all_cols])
            y_prob = pipe.predict_proba(va_sub[all_cols])
            y_eval = va_sub[TARGET_COL]
        else:
            pipe = build_m3_pipeline(
                model_name="lightgbm", imputer_strategy=strat,
                numeric_cols=num_cols, categorical_cols=cat_cols, balanced=True
            )
            pipe.fit(df_train[all_cols], y_train)
            y_pred = pipe.predict(df_val[all_cols])
            y_prob = pipe.predict_proba(df_val[all_cols])
            y_eval = y_val

        metrics = compute_all_metrics(y_eval, y_pred, y_prob, pipe_classes=pipe.classes_)
        row = {
            "Experiment": "Ablation_1_Imputation",
            "Strategy": strat,
            "Macro_F1": metrics["macro_f1"],
            "Balanced_Acc": metrics["balanced_accuracy"],
            "ROC_AUC_OvR": metrics["roc_auc_ovr"],
            "AD_Sensitivity": metrics["per_class"]["AD"]["sensitivity"],
            "MCI_Sensitivity": metrics["per_class"]["MCI"]["sensitivity"],
            "CN_Sensitivity": metrics["per_class"]["CN"]["sensitivity"]
        }
        records.append(row)
        if tracker:
            tracker.log_metrics(f"Ablation_1_Imputation/{strat}", metrics, step=idx)

    res_df = pd.DataFrame(records)
    print("\nKết quả Ablation 1:")
    print(res_df.to_string(index=False))
    return res_df


def run_ablation_modalities(df_train, df_val, tracker=None):
    """
    Ablation 2: Bóc tách các khối đặc trưng đa phương thức (với missForest + LightGBM)
    1. Demographics Only
    2. Demographics + Cognitive
    3. Demographics + Cognitive + APOE
    4. Full Multimodal (Demographics + Cognitive + APOE + MRI)
    """
    print("\n" + "="*70)
    print("▶ ABLATION 2: BÓC TÁCH CÁC KHỐI ĐẶC TRƯNG ĐA PHƯƠNG THỨC (MULTIMODAL)")
    print("="*70)
    
    y_train = df_train[TARGET_COL]
    y_val   = df_val[TARGET_COL]
    
    demo_num = ["Age", "Education"]
    demo_cat = ["Sex", "Ethnicity", "Race"]
    cog_num  = FEATURE_BLOCKS["cognitive"]
    apoe_num = FEATURE_BLOCKS["genetics"]
    mri_num  = FEATURE_BLOCKS["mri"]
    
    configs = {
        "1_Demographics": (demo_num, demo_cat),
        "2_Demo+Cognitive": (demo_num + cog_num, demo_cat),
        "3_Demo+Cog+APOE": (demo_num + cog_num + apoe_num, demo_cat),
        "4_Full_Multimodal": (demo_num + cog_num + apoe_num + mri_num, demo_cat)
    }
    
    records = []
    for idx, (cfg_name, (n_cols, c_cols)) in enumerate(configs.items()):
        print(f"  --> Đang chạy cấu hình: {cfg_name} (Features: {len(n_cols)} num, {len(c_cols)} cat)...")
        pipe = build_m3_pipeline(
            model_name="lightgbm", imputer_strategy="missforest",
            numeric_cols=n_cols, categorical_cols=c_cols, balanced=True
        )
        pipe.fit(df_train[n_cols + c_cols], y_train)
        y_pred = pipe.predict(df_val[n_cols + c_cols])
        y_prob = pipe.predict_proba(df_val[n_cols + c_cols])
        
        metrics = compute_all_metrics(y_val, y_pred, y_prob, pipe_classes=pipe.classes_)
        row = {
            "Experiment": "Ablation_2_Modalities",
            "Configuration": cfg_name,
            "Macro_F1": metrics["macro_f1"],
            "Balanced_Acc": metrics["balanced_accuracy"],
            "ROC_AUC_OvR": metrics["roc_auc_ovr"],
            "AD_Sensitivity": metrics["per_class"]["AD"]["sensitivity"],
            "MCI_Sensitivity": metrics["per_class"]["MCI"]["sensitivity"]
        }
        records.append(row)
        if tracker:
            tracker.log_metrics(f"Ablation_2_Modalities/{cfg_name}", metrics, step=idx)

    res_df = pd.DataFrame(records)
    print("\nKết quả Ablation 2:")
    print(res_df.to_string(index=False))
    return res_df


def run_ablation_indicators(df_train, df_val, num_cols, cat_cols, tracker=None):
    """
    Ablation 3: Khảo sát vai trò của Protocol Missing Indicators
    - Without Indicators
    - With Protocol Indicators (_missing_indicator)
    """
    print("\n" + "="*70)
    print("▶ ABLATION 3: BIẾN CHỈ BÁO KHUYẾT THEO GIAO THỨC (PROTOCOL INDICATOR)")
    print("="*70)
    
    y_train = df_train[TARGET_COL]
    y_val   = df_val[TARGET_COL]
    
    # Bản không indicator
    clean_num = [c for c in num_cols if not c.endswith("_missing_indicator")]
    # Bản có indicator
    ind_num   = list(num_cols)
    
    cases = {
        "Without_Protocol_Indicators": clean_num,
        "With_Protocol_Indicators": ind_num
    }
    
    records = []
    for idx, (name, n_cols) in enumerate(cases.items()):
        print(f"  --> Đang chạy: {name} ({len(n_cols)} num features)...")
        pipe = build_m3_pipeline(
            model_name="lightgbm", imputer_strategy="missforest",
            numeric_cols=n_cols, categorical_cols=cat_cols, balanced=True
        )
        pipe.fit(df_train[n_cols + cat_cols], y_train)
        y_pred = pipe.predict(df_val[n_cols + cat_cols])
        y_prob = pipe.predict_proba(df_val[n_cols + cat_cols])
        
        metrics = compute_all_metrics(y_val, y_pred, y_prob, pipe_classes=pipe.classes_)
        row = {
            "Experiment": "Ablation_3_Indicators",
            "Condition": name,
            "Macro_F1": metrics["macro_f1"],
            "Balanced_Acc": metrics["balanced_accuracy"],
            "ROC_AUC_OvR": metrics["roc_auc_ovr"],
            "AD_Sensitivity": metrics["per_class"]["AD"]["sensitivity"],
            "MCI_Sensitivity": metrics["per_class"]["MCI"]["sensitivity"]
        }
        records.append(row)
        if tracker:
            tracker.log_metrics(f"Ablation_3_Indicators/{name}", metrics, step=idx)

    res_df = pd.DataFrame(records)
    print("\nKết quả Ablation 3:")
    print(res_df.to_string(index=False))
    return res_df


def run_ablation_imbalance(df_train, df_val, num_cols, cat_cols, tracker=None):
    """
    Ablation 4: Kỹ thuật xử lý mất cân bằng lớp (Uniform vs Balanced weights)
    """
    print("\n" + "="*70)
    print("▶ ABLATION 4: XỬ LÝ MẤT CÂN BẰNG LỚP (CLASS WEIGHTING)")
    print("="*70)
    
    y_train = df_train[TARGET_COL]
    y_val   = df_val[TARGET_COL]
    
    records = []
    for idx, balanced in enumerate([False, True]):
        name = "Balanced_Weights" if balanced else "Uniform_Weights"
        print(f"  --> Đang chạy: {name}...")
        pipe = build_m3_pipeline(
            model_name="lightgbm", imputer_strategy="missforest",
            numeric_cols=num_cols, categorical_cols=cat_cols, balanced=balanced
        )
        pipe.fit(df_train[num_cols + cat_cols], y_train)
        y_pred = pipe.predict(df_val[num_cols + cat_cols])
        y_prob = pipe.predict_proba(df_val[num_cols + cat_cols])
        
        metrics = compute_all_metrics(y_val, y_pred, y_prob, pipe_classes=pipe.classes_)
        row = {
            "Experiment": "Ablation_4_Imbalance",
            "Weighting": name,
            "Macro_F1": metrics["macro_f1"],
            "Balanced_Acc": metrics["balanced_accuracy"],
            "ROC_AUC_OvR": metrics["roc_auc_ovr"],
            "AD_Sensitivity": metrics["per_class"]["AD"]["sensitivity"],
            "AD_Precision": metrics["per_class"]["AD"]["precision"],
            "MCI_Sensitivity": metrics["per_class"]["MCI"]["sensitivity"]
        }
        records.append(row)
        if tracker:
            tracker.log_metrics(f"Ablation_4_Imbalance/{name}", metrics, step=idx)

    res_df = pd.DataFrame(records)
    print("\nKết quả Ablation 4:")
    print(res_df.to_string(index=False))
    return res_df


def run_proposed_benchmark(df_train, df_val, num_cols, cat_cols, tracker=None):
    """
    So sánh mô hình đề xuất:
    - Logistic Regression (Baseline)
    - Random Forest (Baseline)
    - LightGBM (Proposed)
    - XGBoost (Proposed)
    - Voting Ensemble (Proposed Multi-model)
    """
    print("\n" + "="*70)
    print("▶ SO SÁNH CÁC MÔ HÌNH ĐỀ XUẤT (PROPOSED CLASSIFIERS BENCHMARK)")
    print("="*70)
    
    y_train = df_train[TARGET_COL]
    y_val   = df_val[TARGET_COL]
    all_features = num_cols + cat_cols
    
    models = ["logistic_regression", "randomforest", "lightgbm", "xgboost", "ensemble"]
    records = []
    fitted_models = {}
    
    for idx, m_name in enumerate(models):
        print(f"  --> Huấn luyện mô hình: {m_name.upper()}...")
        # Dùng missForest cho các mô hình
        pipe = build_m3_pipeline(
            model_name=m_name, imputer_strategy="missforest",
            numeric_cols=num_cols, categorical_cols=cat_cols, balanced=True
        )
        pipe.fit(df_train[all_features], y_train)
        y_pred = pipe.predict(df_val[all_features])
        y_prob = pipe.predict_proba(df_val[all_features])
        
        metrics = compute_all_metrics(y_val, y_pred, y_prob, pipe_classes=pipe.classes_)
        fitted_models[m_name] = {
            "pipeline": pipe,
            "y_pred": y_pred,
            "y_prob": y_prob,
            "metrics": metrics
        }
        
        row = {
            "Model": m_name,
            "Macro_F1": metrics["macro_f1"],
            "Balanced_Acc": metrics["balanced_accuracy"],
            "ROC_AUC_OvR": metrics["roc_auc_ovr"],
            "AD_Sensitivity": metrics["per_class"]["AD"]["sensitivity"],
            "AD_Specificity": metrics["per_class"]["AD"]["specificity"],
            "MCI_Sensitivity": metrics["per_class"]["MCI"]["sensitivity"],
            "CN_Sensitivity": metrics["per_class"]["CN"]["sensitivity"]
        }
        records.append(row)
        if tracker:
            tracker.log_metrics(f"Proposed_Benchmark/{m_name}", metrics, step=idx)

    res_df = pd.DataFrame(records)
    print("\nBảng tổng hợp Benchmark các mô hình đề xuất:")
    print(res_df.to_string(index=False))
    return res_df, fitted_models
