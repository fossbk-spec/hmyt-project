"""
Milestone 4 – Module: Test Set Evaluation, Bootstrap 95% CI & SHAP Explainable AI
================================================================================
Thực hiện đánh giá khách quan trên tập TEST (523 bệnh nhân) đã được khóa:
1. Đa độ đo y tế chuyên sâu (Sensitivity, Specificity, PPV, NPV, Brier Score, Balanced Acc, Macro F1, ROC-AUC).
2. Bootstrap 95% Confidence Intervals (1,000 lần lặp).
3. So sánh tổng thể Val vs Test (kiểm chứng Overfitting / Data Leakage).
4. XAI với TreeSHAP:
   - Global Feature Importance
   - Beeswarm plots cho từng phân lớp lâm sàng (AD, MCI, CN)
   - Dependence plots (Tương tác giữa thang điểm nhận thức và teo hồi hải mã)
   - Clinical Case Studies: Waterfall plots cho từng ca bệnh điển hình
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
    accuracy_score, f1_score, roc_auc_score, average_precision_score,
    balanced_accuracy_score, confusion_matrix, brier_score_loss,
    matthews_corrcoef, roc_curve, precision_recall_curve, auc
)
from sklearn.calibration import calibration_curve
from sklearn.preprocessing import label_binarize
from scipy.optimize import brentq
from scipy.special import expit
import shap

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_THIS_DIR)
for _p in (_THIS_DIR, _ROOT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from m2_feature_selection import FEATURE_BLOCKS, TARGET_COL, ID_COL, load_and_prep, DATA_PATH
from m2_split import load_split, patient_level_split, assert_no_rid_overlap, save_split, SPLIT_ARTIFACT
from m2_pipeline import NUMERIC_FEATURES, CATEGORICAL_FEATURES
from m2_imputation_comparison import add_protocol_indicators
from m3_models import build_m3_pipeline, SEED

CLASSES = ["CN", "MCI", "AD"]


def align_probabilities(y_prob, pipe_classes, target_classes=CLASSES):
    """Đảm bảo các cột xác suất tuân theo đúng thứ tự: CN (0), MCI (1), AD (2)."""
    pipe_classes_list = list(pipe_classes)
    if pipe_classes_list == target_classes:
        return y_prob
    order = [pipe_classes_list.index(c) for c in target_classes]
    return y_prob[:, order]


def compute_binary_calibration(y_true_bin, y_prob_bin, eps=1e-6):
    """
    Tính các chỉ số hiệu chuẩn xác suất chuẩn TRIPOD+AI / Van Calster et al. (2019):
    - Brier score nhị phân
    - Calibration-in-the-large (CITL, hệ số chặn logistic khi cố định slope = 1; lý tưởng = 0)
    - Calibration slope (hệ số góc hồi quy logistic không phạt trên log-odds; lý tưởng = 1)
    - Expected Calibration Error (ECE, 8 bin phân vị)
    """
    y = np.asarray(y_true_bin, dtype=float)
    p = np.clip(np.asarray(y_prob_bin, dtype=float), eps, 1.0 - eps)
    eta = np.log(p / (1.0 - p))

    brier = float(np.mean((p - y) ** 2))

    # 1. Calibration-in-the-large: sum(expit(alpha + eta)) = sum(y)
    sum_y = float(np.sum(y))
    n = len(y)
    if sum_y <= 0.0 or sum_y >= float(n):
        citl = np.nan
        slope = np.nan
    else:
        try:
            citl = float(brentq(lambda a: float(np.sum(expit(a + eta))) - sum_y, -30.0, 30.0, xtol=1e-10))
        except Exception:
            citl = np.nan

        # 2. Calibration slope: unpenalized logistic regression logit(P(Y=1)) = a0 + b * eta (Newton-Raphson)
        a0, b1 = 0.0, 1.0
        def _nll(a_val, b_val):
            z = a_val + b_val * eta
            return float(np.sum(np.logaddexp(0.0, z) - y * z))

        cur_loss = _nll(a0, b1)
        for _ in range(25):
            z = a0 + b1 * eta
            mu = expit(z)
            w = np.maximum(mu * (1.0 - mu), 1e-12)
            r = y - mu
            g0 = float(np.sum(r))
            g1 = float(np.sum(r * eta))
            if max(abs(g0), abs(g1)) < 1e-8:
                break
            h00 = float(np.sum(w))
            h01 = float(np.sum(w * eta))
            h11 = float(np.sum(w * eta * eta))
            det = h00 * h11 - h01 * h01
            if det <= 1e-14:
                h00 += 1e-8
                h11 += 1e-8
                det = h00 * h11 - h01 * h01
            da = (h11 * g0 - h01 * g1) / det
            db = (-h01 * g0 + h00 * g1) / det
            step = 1.0
            accepted = False
            for _ls in range(10):
                na, nb = a0 + step * da, b1 + step * db
                nl = _nll(na, nb)
                if nl <= cur_loss + 1e-12:
                    a0, b1, cur_loss = na, nb, nl
                    accepted = True
                    break
                step *= 0.5
            if not accepted or max(abs(step * da), abs(step * db)) < 1e-8:
                break
        slope = float(b1)

    # 3. ECE (8 quantile bins)
    quantiles = np.linspace(0.0, 1.0, 9)
    edges = np.unique(np.quantile(p, quantiles))
    if len(edges) <= 2:
        ece = abs(float(np.mean(p) - np.mean(y)))
    else:
        bin_ids = np.digitize(p, edges[1:-1], right=True)
        ece = 0.0
        for b_id in range(len(edges) - 1):
            mask = (bin_ids == b_id)
            if np.any(mask):
                ece += (np.sum(mask) / n) * abs(float(np.mean(p[mask]) - np.mean(y[mask])))

    return {
        "brier": brier,
        "citl": citl,
        "cal_slope": slope,
        "ece": float(ece),
    }


def compute_comprehensive_metrics(y_true, y_pred, y_prob, pipe_classes=None, classes=CLASSES):
    """
    Tính toán tập hợp đầy đủ các độ đo chẩn đoán y tế, phân biệt và hiệu chuẩn xác suất:
    - Accuracy, Macro F1, Balanced Accuracy, Multiclass ROC-AUC (OvR macro), PR-AUC (macro)
    - Multiclass Brier Score (Mean of per-class OvR Brier) & Matthews Correlation Coefficient (MCC)
    - Từng lớp (OvR): Sensitivity, Specificity, PPV, NPV, F1, ROC-AUC, PR-AUC, Brier, CITL, Calibration Slope, ECE
    - Bài toán nhị phân lâm sàng:
      + Sàng lọc suy giảm nhận thức (MCI+AD vs CN)
      + Phân tầng mức độ nặng trên nhóm suy giảm (AD vs MCI)
    """
    if pipe_classes is not None:
        y_prob_ordered = align_probabilities(y_prob, pipe_classes, classes)
    else:
        y_prob_ordered = y_prob

    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    y_bin = label_binarize(y_true_arr, classes=classes)

    acc = accuracy_score(y_true_arr, y_pred_arr)
    macro_f1 = f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
    bal_acc = balanced_accuracy_score(y_true_arr, y_pred_arr)
    mcc = matthews_corrcoef(y_true_arr, y_pred_arr)

    # Multiclass Brier Score (Mean of per-class Brier)
    per_cls_brier = [
        brier_score_loss(y_bin[:, i], y_prob_ordered[:, i])
        for i in range(len(classes))
    ]
    brier = float(np.mean(per_cls_brier))

    try:
        auc_ovr = roc_auc_score(y_bin, y_prob_ordered, multi_class="ovr", average="macro")
    except Exception:
        auc_ovr = np.nan

    try:
        pr_auc_macro = average_precision_score(y_bin, y_prob_ordered, average="macro")
    except Exception:
        pr_auc_macro = np.nan

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=classes)
    
    metrics = {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "balanced_accuracy": float(bal_acc),
        "roc_auc_ovr": float(auc_ovr),
        "pr_auc_macro": float(pr_auc_macro),
        "brier_score": float(brier),
        "mcc": float(mcc),
    }

    per_class = {}
    for i, cls in enumerate(classes):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp

        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        ppv  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        npv  = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        f1_c = (2 * ppv * sens) / (ppv + sens) if (ppv + sens) > 0 else 0.0

        try:
            cls_auc = float(roc_auc_score(y_bin[:, i], y_prob_ordered[:, i]))
        except Exception:
            cls_auc = np.nan
        try:
            cls_prauc = float(average_precision_score(y_bin[:, i], y_prob_ordered[:, i]))
        except Exception:
            cls_prauc = np.nan

        cal_c = compute_binary_calibration(y_bin[:, i], y_prob_ordered[:, i])

        metrics[f"sensitivity_{cls}"] = float(sens)
        metrics[f"specificity_{cls}"] = float(spec)
        metrics[f"ppv_{cls}"] = float(ppv)
        metrics[f"npv_{cls}"] = float(npv)
        metrics[f"f1_{cls}"] = float(f1_c)
        metrics[f"roc_auc_{cls}"] = cls_auc
        metrics[f"pr_auc_{cls}"] = cls_prauc
        metrics[f"brier_{cls}"] = cal_c["brier"]
        metrics[f"citl_{cls}"] = cal_c["citl"]
        metrics[f"cal_slope_{cls}"] = cal_c["cal_slope"]
        metrics[f"ece_{cls}"] = cal_c["ece"]

        per_class[cls] = {
            "sensitivity": float(sens),
            "specificity": float(spec),
            "ppv": float(ppv),
            "npv": float(npv),
            "f1": float(f1_c),
            "roc_auc": cls_auc,
            "pr_auc": cls_prauc,
            "brier": cal_c["brier"],
            "citl": cal_c["citl"],
            "cal_slope": cal_c["cal_slope"],
            "ece": cal_c["ece"],
            "tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn)
        }

    # Bài toán nhị phân 1: Sàng lọc suy giảm nhận thức (MCI+AD vs CN)
    idx_cn = classes.index("CN")
    y_imp = 1 - y_bin[:, idx_cn]
    p_imp = np.clip(1.0 - y_prob_ordered[:, idx_cn], 1e-6, 1.0 - 1e-6)
    cal_imp = compute_binary_calibration(y_imp, p_imp)
    try:
        metrics["roc_auc_Impaired_vs_CN"] = float(roc_auc_score(y_imp, p_imp))
        metrics["pr_auc_Impaired_vs_CN"] = float(average_precision_score(y_imp, p_imp))
    except Exception:
        metrics["roc_auc_Impaired_vs_CN"] = np.nan
        metrics["pr_auc_Impaired_vs_CN"] = np.nan
    metrics["brier_Impaired_vs_CN"] = cal_imp["brier"]
    metrics["citl_Impaired_vs_CN"] = cal_imp["citl"]
    metrics["cal_slope_Impaired_vs_CN"] = cal_imp["cal_slope"]

    # Bài toán nhị phân 2: Phân biệt AD vs MCI trên tập con bệnh nhân có suy giảm nhận thức (Phụ lục §7.2)
    idx_mci = classes.index("MCI")
    idx_ad = classes.index("AD")
    mask_mci_ad = np.isin(y_true_arr, ["MCI", "AD"])
    if np.sum(mask_mci_ad) > 5:
        y_ad_sub = (y_true_arr[mask_mci_ad] == "AD").astype(int)
        denom = np.maximum(y_prob_ordered[mask_mci_ad, idx_mci] + y_prob_ordered[mask_mci_ad, idx_ad], 1e-12)
        p_ad_sub = np.clip(y_prob_ordered[mask_mci_ad, idx_ad] / denom, 1e-6, 1.0 - 1e-6)
        cal_sub = compute_binary_calibration(y_ad_sub, p_ad_sub)
        try:
            metrics["roc_auc_AD_vs_MCI"] = float(roc_auc_score(y_ad_sub, p_ad_sub))
            metrics["pr_auc_AD_vs_MCI"] = float(average_precision_score(y_ad_sub, p_ad_sub))
        except Exception:
            metrics["roc_auc_AD_vs_MCI"] = np.nan
            metrics["pr_auc_AD_vs_MCI"] = np.nan
        metrics["brier_AD_vs_MCI"] = cal_sub["brier"]
        metrics["citl_AD_vs_MCI"] = cal_sub["citl"]
        metrics["cal_slope_AD_vs_MCI"] = cal_sub["cal_slope"]

    return metrics, cm, per_class


def run_bootstrap_ci(y_true, y_pred, y_prob, pipe_classes, n_bootstraps=1000, alpha=0.05, seed=SEED):
    """
    Ước lượng khoảng tin cậy 95% (Bootstrap Percentile Confidence Interval) với 1,000 lần lặp.
    Trả về DataFrame gồm: Metric, Point_Estimate, Bootstrap_Mean, Bootstrap_Std, CI_Lower_95, CI_Upper_95.
    """
    np.random.seed(seed)
    y_prob_ordered = align_probabilities(y_prob, pipe_classes, CLASSES)
    n_samples = len(y_true)
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)

    # Điểm ước lượng gốc (Point estimate)
    point_metrics, _, _ = compute_comprehensive_metrics(y_true, y_pred, y_prob_ordered, CLASSES)

    boot_records = {k: [] for k in point_metrics.keys()}

    for b in range(n_bootstraps):
        idx = np.random.choice(n_samples, size=n_samples, replace=True)
        # Kiểm tra tính hợp lệ của mẫu bootstrap (phải có đủ cả 3 lớp)
        sub_true = y_true_arr[idx]
        if len(np.unique(sub_true)) < len(CLASSES):
            continue

        sub_pred = y_pred_arr[idx]
        sub_prob = y_prob_ordered[idx]

        b_metrics, _, _ = compute_comprehensive_metrics(sub_true, sub_pred, sub_prob, CLASSES)
        for k, v in b_metrics.items():
            boot_records[k].append(v)

    # Tính toán thống kê percentile
    lower_pct = (alpha / 2.0) * 100.0
    upper_pct = (1.0 - alpha / 2.0) * 100.0

    summary_rows = []
    for k in point_metrics.keys():
        vals = np.array([v for v in boot_records[k] if not np.isnan(v)])
        pt = point_metrics[k]
        b_mean = float(np.mean(vals)) if len(vals) > 0 else np.nan
        b_std = float(np.std(vals)) if len(vals) > 0 else np.nan
        ci_low = float(np.percentile(vals, lower_pct)) if len(vals) > 0 else np.nan
        ci_high = float(np.percentile(vals, upper_pct)) if len(vals) > 0 else np.nan

        summary_rows.append({
            "Metric": k,
            "Point_Estimate": round(pt, 4),
            "Bootstrap_Mean": round(b_mean, 4),
            "Bootstrap_Std": round(b_std, 4),
            "CI_Lower_95": round(ci_low, 4),
            "CI_Upper_95": round(ci_high, 4),
            "CI_Range_95": f"[{ci_low:.4f} – {ci_high:.4f}]"
        })

    return pd.DataFrame(summary_rows)


def evaluate_models_on_test_set(train_df, val_df, test_df, num_cols, cat_cols, out_dir="artifacts/milestone4_results"):
    """
    Mở khóa tập Test (523 bệnh nhân) và đánh giá toàn diện các mô hình:
    - Logistic Regression
    - Random Forest
    - LightGBM
    - XGBoost
    - Voting Ensemble
    """
    os.makedirs(out_dir, exist_ok=True)
    all_features = num_cols + cat_cols
    y_train = train_df[TARGET_COL]
    y_val = val_df[TARGET_COL]
    y_test = test_df[TARGET_COL]

    model_names = ["logistic_regression", "randomforest", "lightgbm", "xgboost", "ensemble"]
    
    val_results = []
    test_results = []
    ci_results_all = {}
    fitted_pipelines = {}
    test_predictions = {}

    print("\n" + "="*80)
    print("▶ MỞ KHÓA TẬP TEST & ĐÁNH GIÁ 5 MÔ HÌNH (WITH 1000 BOOTSTRAP 95% CI)")
    print("="*80)

    for m_name in model_names:
        print(f"\n  [Model: {m_name.upper()}]")
        print("  --> Huấn luyện pipeline trên Train Set (2,439 bệnh nhân)...")
        pipe = build_m3_pipeline(
            model_name=m_name,
            imputer_strategy="missforest",
            numeric_cols=num_cols,
            categorical_cols=cat_cols,
            balanced=True,
            seed=SEED
        )
        pipe.fit(train_df[all_features], y_train)
        fitted_pipelines[m_name] = pipe

        # Đánh giá trên Validation Set
        val_pred = pipe.predict(val_df[all_features])
        val_prob = pipe.predict_proba(val_df[all_features])
        val_metrics, _, _ = compute_comprehensive_metrics(y_val, val_pred, val_prob, pipe.classes_)
        val_metrics["Model"] = m_name
        val_results.append(val_metrics)

        # Đánh giá trên Test Set (Chính thức)
        print("  --> Đánh giá trên Test Set (523 bệnh nhân)...")
        test_pred = pipe.predict(test_df[all_features])
        test_prob = pipe.predict_proba(test_df[all_features])
        test_prob_ordered = align_probabilities(test_prob, pipe.classes_, CLASSES)
        test_metrics, test_cm, test_per_class = compute_comprehensive_metrics(y_test, test_pred, test_prob_ordered, CLASSES)
        test_metrics["Model"] = m_name
        test_results.append(test_metrics)

        test_predictions[m_name] = {
            "y_pred": test_pred,
            "y_prob": test_prob_ordered,
            "cm": test_cm,
            "per_class": test_per_class
        }

        # Bootstrap 95% CI
        print(f"  --> Chạy 1,000 lần Bootstrap CI cho {m_name}...")
        df_ci = run_bootstrap_ci(y_test, test_pred, test_prob_ordered, CLASSES, n_bootstraps=1000, seed=SEED)
        df_ci["Model"] = m_name
        ci_results_all[m_name] = df_ci

        print(f"      Macro F1 Test: {test_metrics['macro_f1']:.4f} | 95% CI: {df_ci.loc[df_ci['Metric']=='macro_f1', 'CI_Range_95'].values[0]}")
        print(f"      ROC-AUC Test : {test_metrics['roc_auc_ovr']:.4f} | 95% CI: {df_ci.loc[df_ci['Metric']=='roc_auc_ovr', 'CI_Range_95'].values[0]}")
        print(f"      AD Sens Test : {test_metrics['sensitivity_AD']:.4f} | 95% CI: {df_ci.loc[df_ci['Metric']=='sensitivity_AD', 'CI_Range_95'].values[0]}")

    df_val_res = pd.DataFrame(val_results)
    df_test_res = pd.DataFrame(test_results)
    df_ci_combined = pd.concat([ci_results_all[m] for m in model_names], ignore_index=True)

    # Lưu kết quả bảng
    df_val_res.to_csv(os.path.join(out_dir, "val_metrics_comparison.csv"), index=False)
    df_test_res.to_csv(os.path.join(out_dir, "test_metrics_comparison.csv"), index=False)
    df_ci_combined.to_csv(os.path.join(out_dir, "test_bootstrap_ci_1000.csv"), index=False)

    return df_val_res, df_test_res, df_ci_combined, fitted_pipelines, test_predictions


def run_shap_analysis(pipeline, train_df, test_df, num_cols, cat_cols, out_dir="artifacts/milestone4_results"):
    """
    Thực hiện giải thích mô hình XAI bằng SHAP TreeExplainer trên mô hình tốt nhất (LightGBM):
    1. Trích xuất ma trận đặc trưng sau tiền xử lý.
    2. Tính toán SHAP values (523 bệnh nhân test, 17 đặc trưng, 3 phân lớp).
    3. Trực quan hóa Global Importance, Class-specific Beeswarm plots, Dependence, và Case Studies.
    """
    print("\n" + "="*80)
    print("▶ TRIỂN KHAI GIẢI THÍCH MÔ HÌNH XAI VỚI SHAP (TREE-SHAP)")
    print("="*80)

    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    all_features = num_cols + cat_cols
    preproc = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]

    # Ánh xạ feature names thân thiện y khoa
    feature_labels = {
        "Age": "Tuổi (Age)",
        "Education": "Số năm đi học (Education)",
        "ADAS13": "Thang đo ADAS-Cog-13",
        "ADAS11": "Thang đo ADAS-Cog-11",
        "FAQTOTAL": "Thang đo sinh hoạt FAQ",
        "Composite_Memory": "Điểm tổng hợp Trí nhớ",
        "Composite_Executive": "Điểm tổng hợp Điều hành",
        "Composite_Language": "Điểm tổng hợp Ngôn ngữ",
        "Composite_Visuospatial": "Điểm tổng hợp Thị không gian",
        "Composite_Language_missing_indicator": "Chỉ báo khuyết Ngôn ngữ",
        "Composite_Visuospatial_missing_indicator": "Chỉ báo khuyết Thị không gian",
        "Hippocampus_Total": "Thể tích Hồi hải mã toàn phần",
        "Ventricles_Total": "Thể tích Não thất toàn phần",
        "Entorhinal_Thickness_Avg": "Độ dày Vỏ não nội khứu",
        "BrainSegVol_to_eTIV_combat": "Tỷ lệ thể tích não / TIV",
        "APOE4_Count": "Số alen APOE ε4",
        "Sex": "Giới tính (Sex)",
        "Ethnicity": "Dân tộc (Ethnicity)",
        "Race": "Chủng tộc (Race)"
    }
    pretty_names = [feature_labels.get(f, f) for f in all_features]

    # Tiền xử lý tập test
    print("  --> Tiền xử lý dữ liệu test qua pipeline preprocessor...")
    X_test_trans = preproc.transform(test_df[all_features])

    print("  --> Khởi tạo SHAP TreeExplainer cho LightGBM...")
    explainer = shap.TreeExplainer(clf)
    shap_explanation = explainer(X_test_trans)

    # Gán feature names
    shap_explanation.feature_names = pretty_names
    shap_explanation.data = X_test_trans

    # Xác định chỉ số của từng lớp theo clf.classes_
    class_order = list(clf.classes_)
    idx_ad  = class_order.index("AD")
    idx_cn  = class_order.index("CN")
    idx_mci = class_order.index("MCI")
    print(f"  --> Ánh xạ thứ tự lớp: AD={idx_ad}, CN={idx_cn}, MCI={idx_mci}")

    # 1. SHAP Global Feature Importance (Bar plot đa lớp)
    print("  --> Vẽ biểu đồ 1: SHAP Global Feature Importance đa lớp...")
    fig, ax = plt.subplots(figsize=(10, 7))
    mean_abs_ad  = np.mean(np.abs(shap_explanation.values[:, :, idx_ad]), axis=0)
    mean_abs_mci = np.mean(np.abs(shap_explanation.values[:, :, idx_mci]), axis=0)
    mean_abs_cn  = np.mean(np.abs(shap_explanation.values[:, :, idx_cn]), axis=0)
    total_importance = mean_abs_ad + mean_abs_mci + mean_abs_cn

    sort_idx = np.argsort(total_importance)
    y_pos = np.arange(len(pretty_names))

    ax.barh(y_pos, [mean_abs_cn[i] for i in sort_idx], color="#2ca02c", alpha=0.85, label="CN (Bình thường)")
    ax.barh(y_pos, [mean_abs_mci[i] for i in sort_idx], left=[mean_abs_cn[i] for i in sort_idx], color="#ff7f0e", alpha=0.85, label="MCI (Suy giảm nhẹ)")
    ax.barh(y_pos, [mean_abs_ad[i] for i in sort_idx], left=[mean_abs_cn[i] + mean_abs_mci[i] for i in sort_idx], color="#d62728", alpha=0.85, label="AD (Alzheimer)")
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels([pretty_names[i] for i in sort_idx], fontsize=9)
    ax.set_xlabel("Mean |SHAP Value| (Mức độ đóng góp trung bình)", fontsize=11, fontweight="bold")
    ax.set_title("SHAP Global Feature Importance: Đóng góp đa phương thức trong phân loại ADNI", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    fig.savefig(os.path.join(plots_dir, "shap_global_importance.png"), dpi=200)
    plt.close(fig)

    # 2. SHAP Beeswarm Plot cho lớp AD (Phân biệt đặc trưng làm tăng nguy cơ Alzheimer)
    print("  --> Vẽ biểu đồ 2: SHAP Beeswarm Plot cho lớp AD...")
    exp_ad = shap.Explanation(
        values=shap_explanation.values[:, :, idx_ad],
        base_values=shap_explanation.base_values[:, idx_ad] if shap_explanation.base_values.ndim > 1 else shap_explanation.base_values,
        data=X_test_trans,
        feature_names=pretty_names
    )
    fig = plt.figure(figsize=(10, 7))
    shap.plots.beeswarm(exp_ad, max_display=14, show=False)
    plt.title("SHAP Beeswarm Summary: Đóng góp đặc trưng dự báo Alzheimer (AD)", fontsize=12, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "shap_beeswarm_AD.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # 3. SHAP Beeswarm Plot cho lớp CN (Đặc trưng bảo vệ / bình thường)
    print("  --> Vẽ biểu đồ 3: SHAP Beeswarm Plot cho lớp CN...")
    exp_cn = shap.Explanation(
        values=shap_explanation.values[:, :, idx_cn],
        base_values=shap_explanation.base_values[:, idx_cn] if shap_explanation.base_values.ndim > 1 else shap_explanation.base_values,
        data=X_test_trans,
        feature_names=pretty_names
    )
    fig = plt.figure(figsize=(10, 7))
    shap.plots.beeswarm(exp_cn, max_display=14, show=False)
    plt.title("SHAP Beeswarm Summary: Đặc trưng bảo vệ nhận thức bình thường (CN)", fontsize=12, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "shap_beeswarm_CN.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # 4. SHAP Beeswarm Plot cho lớp MCI (Giai đoạn chuyển tiếp)
    print("  --> Vẽ biểu đồ 4: SHAP Beeswarm Plot cho lớp MCI...")
    exp_mci = shap.Explanation(
        values=shap_explanation.values[:, :, idx_mci],
        base_values=shap_explanation.base_values[:, idx_mci] if shap_explanation.base_values.ndim > 1 else shap_explanation.base_values,
        data=X_test_trans,
        feature_names=pretty_names
    )
    fig = plt.figure(figsize=(10, 7))
    shap.plots.beeswarm(exp_mci, max_display=14, show=False)
    plt.title("SHAP Beeswarm Summary: Phân biệt suy giảm nhận thức nhẹ (MCI)", fontsize=12, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "shap_beeswarm_MCI.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # 5. SHAP Dependence Plot: ADAS13 vs Hippocampus_Total
    print("  --> Vẽ biểu đồ 5: SHAP Dependence Plot (ADAS13 vs Hippocampus)...")
    idx_adas = all_features.index("ADAS13") if "ADAS13" in all_features else 0
    idx_hippo = all_features.index("Hippocampus_Total") if "Hippocampus_Total" in all_features else 1
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(
        X_test_trans[:, idx_adas],
        shap_explanation.values[:, idx_adas, idx_ad],
        c=X_test_trans[:, idx_hippo],
        cmap="coolwarm_r",
        alpha=0.8,
        edgecolor="k",
        linewidth=0.5
    )
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Thể tích Hồi hải mã (chuẩn hóa)", fontsize=10)
    ax.set_xlabel("Điểm ADAS-Cog-13 (chuẩn hóa)", fontsize=11, fontweight="bold")
    ax.set_ylabel("SHAP Value cho phân lớp AD", fontsize=11, fontweight="bold")
    ax.set_title("SHAP Dependence: Tương tác giữa suy giảm ADAS-Cog và teo Hồi hải mã", fontsize=11, fontweight="bold")
    ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)
    plt.tight_layout()
    fig.savefig(os.path.join(plots_dir, "shap_dependence_adas13_hippocampus.png"), dpi=200)
    plt.close(fig)

    # 6. Clinical Case Studies: Waterfall Plots cho 4 bệnh nhân điển hình
    print("  --> Tạo 4 Ca nghiên cứu lâm sàng (Clinical Case Studies)...")
    y_test_arr = np.array(test_df[TARGET_COL])
    test_preds = pipeline.predict(test_df[all_features])
    test_probs = pipeline.predict_proba(test_df[all_features])
    test_probs_ordered = align_probabilities(test_probs, pipeline.classes_, CLASSES)

    # Ca 1: True Positive AD (Bệnh nhân AD chẩn đoán chính xác với xác suất cao)
    ad_tp_indices = [i for i in range(len(y_test_arr)) if y_test_arr[i] == "AD" and test_preds[i] == "AD"]
    case_ad_idx = ad_tp_indices[int(np.argmax([test_probs_ordered[i, 2] for i in ad_tp_indices]))]

    # Ca 2: True Negative CN (Người bình thường khỏe mạnh, xác suất CN cao nhất)
    cn_tn_indices = [i for i in range(len(y_test_arr)) if y_test_arr[i] == "CN" and test_preds[i] == "CN"]
    case_cn_idx = cn_tn_indices[int(np.argmax([test_probs_ordered[i, 0] for i in cn_tn_indices]))]

    # Ca 3: MCI Case (Bệnh nhân MCI chẩn đoán chuẩn xác)
    mci_indices = [i for i in range(len(y_test_arr)) if y_test_arr[i] == "MCI" and test_preds[i] == "MCI"]
    case_mci_idx = mci_indices[int(np.argmax([test_probs_ordered[i, 1] for i in mci_indices]))]

    # Ca 4: Borderline / Vùng ranh giới (Xác suất giữa MCI và AD suýt soát nhất)
    eligible_border = [i for i in range(len(y_test_arr)) if test_probs_ordered[i, 0] < 0.20]
    if eligible_border:
        diffs = [abs(test_probs_ordered[i, 1] - test_probs_ordered[i, 2]) for i in eligible_border]
        borderline_idx = eligible_border[int(np.argmin(diffs))]
    else:
        diffs = [abs(test_probs_ordered[i, 1] - test_probs_ordered[i, 2]) for i in range(len(y_test_arr))]
        borderline_idx = int(np.argmin(diffs))

    cases = [
        ("case_study_1_true_AD", case_ad_idx, idx_ad, "Ca 1: True Positive Alzheimer (AD) - Xác suất P(AD)={:.2f}%"),
        ("case_study_2_true_CN", case_cn_idx, idx_cn, "Ca 2: True Negative Bình thường (CN) - Xác suất P(CN)={:.2f}%"),
        ("case_study_3_true_MCI", case_mci_idx, idx_mci, "Ca 3: True Positive Suy giảm nhẹ (MCI) - Xác suất P(MCI)={:.2f}%"),
        ("case_study_4_borderline", borderline_idx, idx_ad, "Ca 4: Ca ranh giới khó (MCI/AD) - Xác suất P(AD)={:.2f}%, P(MCI)={:.2f}%")
    ]

    case_metadata = []
    for fname, patient_idx, class_idx, title_tpl in cases:
        rid = test_df.iloc[patient_idx][ID_COL]
        true_dx = y_test_arr[patient_idx]
        pred_dx = test_preds[patient_idx]
        p_cn = test_probs_ordered[patient_idx, 0] * 100
        p_mci = test_probs_ordered[patient_idx, 1] * 100
        p_ad = test_probs_ordered[patient_idx, 2] * 100

        single_exp = shap.Explanation(
            values=shap_explanation.values[patient_idx, :, class_idx],
            base_values=shap_explanation.base_values[patient_idx, class_idx] if shap_explanation.base_values.ndim > 1 else shap_explanation.base_values[class_idx],
            data=X_test_trans[patient_idx],
            feature_names=pretty_names
        )

        fig = plt.figure(figsize=(10, 6))
        shap.plots.waterfall(single_exp, max_display=10, show=False)
        if "borderline" in fname:
            title = title_tpl.format(p_ad, p_mci)
        elif class_idx == idx_ad:
            title = title_tpl.format(p_ad)
        elif class_idx == idx_cn:
            title = title_tpl.format(p_cn)
        else:
            title = title_tpl.format(p_mci)
            
        plt.title(f"{title} | RID={rid} (Thực tế: {true_dx}, Dự đoán: {pred_dx})", fontsize=10, fontweight="bold", pad=12)
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, f"{fname}.png"), dpi=200, bbox_inches="tight")
        plt.close()

        case_metadata.append({
            "case_id": fname,
            "patient_index": int(patient_idx),
            "RID": int(rid),
            "True_Diagnosis": str(true_dx),
            "Predicted_Diagnosis": str(pred_dx),
            "Prob_CN": round(p_cn, 2),
            "Prob_MCI": round(p_mci, 2),
            "Prob_AD": round(p_ad, 2),
            "plot_path": os.path.join(plots_dir, f"{fname}.png")
        })

    # Lưu metadata các ca bệnh
    with open(os.path.join(out_dir, "clinical_case_studies.json"), "w", encoding="utf-8") as f:
        json.dump(case_metadata, f, indent=2, ensure_ascii=False)

    # Lưu bảng tầm quan trọng đặc trưng trung bình
    importance_df = pd.DataFrame({
        "Feature": all_features,
        "Feature_VN": pretty_names,
        "Mean_Abs_SHAP_Total": total_importance,
        "Mean_Abs_SHAP_AD": mean_abs_ad,
        "Mean_Abs_SHAP_MCI": mean_abs_mci,
        "Mean_Abs_SHAP_CN": mean_abs_cn
    }).sort_values(by="Mean_Abs_SHAP_Total", ascending=False)
    importance_df.to_csv(os.path.join(out_dir, "shap_feature_importance.csv"), index=False)

    print("✓ Hoàn thành phân tích SHAP và xuất toàn bộ đồ thị!")
    return importance_df, case_metadata


def generate_evaluation_plots(y_test, df_val_res, df_test_res, df_ci, test_predictions, out_dir="artifacts/milestone4_results"):
    """
    Sinh các đồ thị trực quan hóa chuẩn mực báo cáo:
    1. Benchmark Comparison Bar với error bars 95% CI (Macro F1 & ROC-AUC).
    2. Ma trận nhầm lẫn (Confusion Matrix) của 5 mô hình trên Test Set.
    3. Đường cong ROC đa lớp (OvR) và Precision-Recall (PR) Curves.
    4. Biểu đồ Calibration (Reliability Diagram) và Brier Score.
    5. So sánh Val vs Test (Kiểm tra Overfitting).
    """
    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    models = list(df_test_res["Model"])
    y_test_arr = np.array(y_test)
    y_bin = label_binarize(y_test_arr, classes=CLASSES)

    # 1. Bar chart với 95% CI
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(models))
    width = 0.35

    f1_pts = []
    f1_err_low = []
    f1_err_high = []
    auc_pts = []
    auc_err_low = []
    auc_err_high = []

    for m in models:
        sub_ci = df_ci[df_ci["Model"] == m]
        # F1
        f1_row = sub_ci[sub_ci["Metric"] == "macro_f1"].iloc[0]
        pt_f1 = f1_row["Point_Estimate"]
        f1_pts.append(pt_f1)
        f1_err_low.append(pt_f1 - f1_row["CI_Lower_95"])
        f1_err_high.append(f1_row["CI_Upper_95"] - pt_f1)

        # AUC
        auc_row = sub_ci[sub_ci["Metric"] == "roc_auc_ovr"].iloc[0]
        pt_auc = auc_row["Point_Estimate"]
        auc_pts.append(pt_auc)
        auc_err_low.append(pt_auc - auc_row["CI_Lower_95"])
        auc_err_high.append(auc_row["CI_Upper_95"] - pt_auc)

    rects1 = ax.bar(x - width/2, f1_pts, width, yerr=[f1_err_low, f1_err_high],
                    capsize=5, label="Macro F1 (95% CI)", color="#1f77b4", alpha=0.85)
    rects2 = ax.bar(x + width/2, auc_pts, width, yerr=[auc_err_low, auc_err_high],
                    capsize=5, label="ROC-AUC OvR (95% CI)", color="#ff7f0e", alpha=0.85)

    ax.set_ylabel("Điểm số (Scores)", fontsize=11, fontweight="bold")
    ax.set_title("Đánh giá mô hình trên tập Test độc lập (523 bệnh nhân) với 95% Bootstrap CI", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() for m in models], fontsize=10, fontweight="bold")
    ax.set_ylim(0.60, 1.0)
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for r in rects1:
        h = r.get_height()
        ax.annotate(f"{h:.3f}", xy=(r.get_x() + r.get_width()/2, h), xytext=(0, 6),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")
    for r in rects2:
        h = r.get_height()
        ax.annotate(f"{h:.3f}", xy=(r.get_x() + r.get_width()/2, h), xytext=(0, 6),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    fig.savefig(os.path.join(plots_dir, "test_benchmark_ci_bars.png"), dpi=200)
    plt.close(fig)

    # 2. Confusion Matrices (5 mô hình)
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.5))
    for i, m in enumerate(models):
        cm = np.array(test_predictions[m]["cm"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[i],
                    xticklabels=CLASSES, yticklabels=CLASSES, cbar=False)
        axes[i].set_title(f"{m.upper()}\n(Macro F1: {df_test_res.loc[df_test_res['Model']==m, 'macro_f1'].values[0]:.3f})", fontsize=11, fontweight="bold")
        axes[i].set_xlabel("Dự đoán (Predicted)", fontsize=10)
        if i == 0:
            axes[i].set_ylabel("Thực tế (True Label)", fontsize=10)
        else:
            axes[i].set_ylabel("")
    plt.tight_layout()
    fig.savefig(os.path.join(plots_dir, "test_confusion_matrices.png"), dpi=200)
    plt.close(fig)

    # 3. Multiclass ROC Curves trên Test Set (LightGBM & Ensemble)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    best_models = ["lightgbm", "ensemble"]
    colors = {"CN": "#2ca02c", "MCI": "#ff7f0e", "AD": "#d62728"}

    for ax_idx, bm in enumerate(best_models):
        ax = axes[ax_idx]
        y_prob = test_predictions[bm]["y_prob"]
        for c_idx, c_name in enumerate(CLASSES):
            fpr, tpr, _ = roc_curve(y_bin[:, c_idx], y_prob[:, c_idx])
            c_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=colors[c_name], lw=2, label=f"{c_name} (AUC = {c_auc:.3f})")
        ax.plot([0, 1], [0, 1], color="grey", lw=1.5, linestyle="--")
        auc_macro = df_test_res.loc[df_test_res["Model"]==bm, "roc_auc_ovr"].values[0]
        ax.set_title(f"ROC Curves (Test): {bm.upper()} (Macro AUC = {auc_macro:.3f})", fontsize=11, fontweight="bold")
        ax.set_xlabel("1 - Specificity (False Positive Rate)", fontsize=10)
        ax.set_ylabel("Sensitivity (True Positive Rate)", fontsize=10)
        ax.legend(loc="lower right")
        ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    fig.savefig(os.path.join(plots_dir, "test_multiclass_roc_curves.png"), dpi=200)
    plt.close(fig)

    # 4. Precision-Recall Curves trên Test Set
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax_idx, bm in enumerate(best_models):
        ax = axes[ax_idx]
        y_prob = test_predictions[bm]["y_prob"]
        for c_idx, c_name in enumerate(CLASSES):
            prec, rec, _ = precision_recall_curve(y_bin[:, c_idx], y_prob[:, c_idx])
            pr_auc = auc(rec, prec)
            ax.plot(rec, prec, color=colors[c_name], lw=2, label=f"{c_name} (PR-AUC = {pr_auc:.3f})")
        ax.set_title(f"Precision-Recall Curves: {bm.upper()}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Recall (Sensitivity)", fontsize=10)
        ax.set_ylabel("Precision (PPV)", fontsize=10)
        ax.legend(loc="lower left")
        ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    fig.savefig(os.path.join(plots_dir, "test_precision_recall_curves.png"), dpi=200)
    plt.close(fig)

    # 5. So sánh Val vs Test (Generalization Gap)
    fig, ax = plt.subplots(figsize=(9, 5))
    val_f1 = df_val_res["macro_f1"].values
    test_f1 = df_test_res["macro_f1"].values
    gap = test_f1 - val_f1

    x_pos = np.arange(len(models))
    ax.bar(x_pos - width/2, val_f1, width, label="Validation Set (523 mẫu)", color="#3498db", alpha=0.85)
    ax.bar(x_pos + width/2, test_f1, width, label="Test Set (523 mẫu)", color="#2ecc71", alpha=0.85)

    ax.set_ylabel("Macro F1", fontsize=11, fontweight="bold")
    ax.set_title("Kiểm chứng Không Rò rỉ (Zero-Leakage): So sánh Macro F1 giữa Val và Test", fontsize=12, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([m.upper() for m in models], fontsize=10, fontweight="bold")
    ax.set_ylim(0.65, 0.90)
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for i in range(len(models)):
        g_text = f"Δ={gap[i]:+.3f}"
        ax.text(x_pos[i], max(val_f1[i], test_f1[i]) + 0.015, g_text, ha="center", fontsize=9, fontweight="bold", color="#e74c3c" if abs(gap[i]) > 0.05 else "#27ae60")

    plt.tight_layout()
    fig.savefig(os.path.join(plots_dir, "test_val_generalization_gap.png"), dpi=200)
    plt.close(fig)

    # 6. Calibration Curves (Reliability Diagrams): OvR cho AD, MCI, CN + Nhị phân AD vs MCI
    model_palette = {
        "logistic_regression": ("#1f77b4", "o", "Logistic Reg."),
        "randomforest": ("#2ca02c", "s", "Random Forest"),
        "lightgbm": ("#d62728", "^", "LightGBM"),
        "xgboost": ("#9467bd", "D", "XGBoost"),
        "ensemble": ("#ff7f0e", "P", "Voting Ensemble"),
    }
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    panel_specs = [
        (axes[0, 0], "AD_OvR", "Hiệu chuẩn xác suất: Lớp AD vs. Phần còn lại (OvR)"),
        (axes[0, 1], "AD_vs_MCI", "Hiệu chuẩn nhị phân: AD vs. MCI (trên nhóm suy giảm, n=294)"),
        (axes[1, 0], "Impaired_vs_CN", "Hiệu chuẩn sàng lọc: Suy giảm nhận thức (MCI+AD) vs. CN"),
        (axes[1, 1], "MCI_OvR", "Hiệu chuẩn xác suất: Lớp MCI vs. Phần còn lại (OvR)"),
    ]
    idx_cn = CLASSES.index("CN")
    idx_mci = CLASSES.index("MCI")
    idx_ad = CLASSES.index("AD")
    mask_mci_ad = np.isin(y_test_arr, ["MCI", "AD"])

    for ax_p, mode, p_title in panel_specs:
        ax_p.plot([0, 1], [0, 1], "k--", lw=1.3, label="Chuẩn định lý tưởng (y = x)")
        for m in models:
            col_c, marker_c, lbl_c = model_palette.get(m, ("#333333", "o", m))
            y_prob_m = test_predictions[m]["y_prob"]
            if mode == "AD_OvR":
                yb = y_bin[:, idx_ad]
                pb = y_prob_m[:, idx_ad]
                b_key, c_key, s_key = "brier_AD", "citl_AD", "cal_slope_AD"
            elif mode == "MCI_OvR":
                yb = y_bin[:, idx_mci]
                pb = y_prob_m[:, idx_mci]
                b_key, c_key, s_key = "brier_MCI", "citl_MCI", "cal_slope_MCI"
            elif mode == "Impaired_vs_CN":
                yb = 1 - y_bin[:, idx_cn]
                pb = 1.0 - y_prob_m[:, idx_cn]
                b_key, c_key, s_key = "brier_Impaired_vs_CN", "citl_Impaired_vs_CN", "cal_slope_Impaired_vs_CN"
            else:
                yb = (y_test_arr[mask_mci_ad] == "AD").astype(int)
                denom = np.maximum(y_prob_m[mask_mci_ad, idx_mci] + y_prob_m[mask_mci_ad, idx_ad], 1e-12)
                pb = y_prob_m[mask_mci_ad, idx_ad] / denom
                b_key, c_key, s_key = "brier_AD_vs_MCI", "citl_AD_vs_MCI", "cal_slope_AD_vs_MCI"

            prob_true, prob_pred = calibration_curve(yb, np.clip(pb, 0.0, 1.0), n_bins=8, strategy="quantile")
            row_m = df_test_res.loc[df_test_res["Model"] == m].iloc[0]
            lbl = f"{lbl_c} (Brier={row_m[b_key]:.3f}, CITL={row_m[c_key]:+.2f}, Slope={row_m[s_key]:.2f})"
            ax_p.plot(prob_pred, prob_true, marker=marker_c, color=col_c, lw=1.8, markersize=5, label=lbl)

        ax_p.set_title(p_title, fontsize=10.5, fontweight="bold")
        ax_p.set_xlabel("Xác suất dự đoán trung bình (Mean Predicted Probability)", fontsize=9.5)
        ax_p.set_ylabel("Tần suất quan sát thực tế (Observed Event Fraction)", fontsize=9.5)
        ax_p.set_xlim(-0.02, 1.02)
        ax_p.set_ylim(-0.02, 1.02)
        ax_p.grid(True, linestyle="--", alpha=0.45)
        ax_p.legend(loc="upper left", fontsize=7.6, frameon=True)

    plt.suptitle("Đường cong Hiệu chuẩn Xác suất (Reliability Diagrams) trên Tập Test Độc lập (N = 523)", fontsize=12.5, fontweight="bold", y=0.995)
    plt.tight_layout()
    fig.savefig(os.path.join(plots_dir, "test_calibration_curves.png"), dpi=200)
    plt.close(fig)

    print("✓ Đã sinh đầy đủ các biểu đồ đánh giá tổng hợp (kèm Reliability Diagrams)!")


def export_calibration_summary_table(df_ci_combined, out_csv_path):
    """Trích xuất bảng chuyên biệt về AUC, Brier, CITL, Calibration Slope kèm 95% Bootstrap CI."""
    keep_metrics = [
        "roc_auc_ovr", "pr_auc_macro", "brier_score",
        "roc_auc_AD", "pr_auc_AD", "brier_AD", "citl_AD", "cal_slope_AD", "ece_AD",
        "roc_auc_AD_vs_MCI", "pr_auc_AD_vs_MCI", "brier_AD_vs_MCI", "citl_AD_vs_MCI", "cal_slope_AD_vs_MCI",
        "roc_auc_Impaired_vs_CN", "pr_auc_Impaired_vs_CN", "brier_Impaired_vs_CN", "citl_Impaired_vs_CN", "cal_slope_Impaired_vs_CN",
        "roc_auc_MCI", "brier_MCI", "citl_MCI", "cal_slope_MCI",
        "roc_auc_CN", "brier_CN", "citl_CN", "cal_slope_CN",
    ]
    sub = df_ci_combined[df_ci_combined["Metric"].isin(keep_metrics)].copy()
    cols = ["Model", "Metric", "Point_Estimate", "Bootstrap_Mean", "Bootstrap_Std", "CI_Lower_95", "CI_Upper_95", "CI_Range_95"]
    sub = sub[cols]
    sub.to_csv(out_csv_path, index=False)
    return sub


if __name__ == "__main__":
    import argparse
    warnings.filterwarnings("ignore")

    parser = argparse.ArgumentParser(description="Milestone 4: Test Evaluation, Calibration, 1000x Bootstrap 95% CI & TreeSHAP")
    parser.add_argument("--data-path", default=DATA_PATH, help="Đường dẫn tới file CSV cohort baseline ADNI")
    parser.add_argument("--out-dir", default="report/results", help="Thư mục lưu CSV và PNG kết quả kiểm chứng")
    parser.add_argument("--with-indicators", action="store_true", default=True, help="Bật 2 cờ _missing_indicator (19 đầu vào)")
    args = parser.parse_args()

    df = load_and_prep(args.data_path)
    if args.with_indicators:
        df = add_protocol_indicators(df)

    if os.path.exists(SPLIT_ARTIFACT):
        split_dict = load_split(SPLIT_ARTIFACT)
        assert_no_rid_overlap(df, split_dict)
    else:
        split_dict = patient_level_split(df, seed=SEED)
        assert_no_rid_overlap(df, split_dict)
        save_split(split_dict, SPLIT_ARTIFACT)

    train_df = df.iloc[split_dict["train"]].reset_index(drop=True)
    val_df   = df.iloc[split_dict["val"]].reset_index(drop=True)
    test_df  = df.iloc[split_dict["test"]].reset_index(drop=True)

    num_cols = [c for c in NUMERIC_FEATURES if c in df.columns]
    if args.with_indicators:
        for ind_c in ["Composite_Language_missing_indicator", "Composite_Visuospatial_missing_indicator"]:
            if ind_c in df.columns and ind_c not in num_cols:
                num_cols.append(ind_c)
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]

    print(f"\n[Cấu hình đặc trưng] {len(num_cols)} biến số + {len(cat_cols)} biến phân loại = {len(num_cols)+len(cat_cols)} đầu vào")
    df_val_res, df_test_res, df_ci_combined, fitted_pipelines, test_predictions = evaluate_models_on_test_set(
        train_df, val_df, test_df, num_cols, cat_cols, out_dir=args.out_dir
    )
    cal_csv = os.path.join(args.out_dir, "test_calibration_ci_1000.csv")
    export_calibration_summary_table(df_ci_combined, cal_csv)
    print(f"✓ Đã xuất bảng Calibration + 95% CI: {cal_csv}")

    generate_evaluation_plots(test_df[TARGET_COL], df_val_res, df_test_res, df_ci_combined, test_predictions, out_dir=args.out_dir)
    run_shap_analysis(fitted_pipelines["lightgbm"], train_df, test_df, num_cols, cat_cols, out_dir=args.out_dir)
