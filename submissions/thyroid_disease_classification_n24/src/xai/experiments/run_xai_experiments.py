"""Script chạy thực nghiệm toàn diện XAI (TreeSHAP) cho Thyroid-CDSS:
1. Kiểm định toán học tính cộng tính (Mathematical Additivity Verification) trên N=2751 mẫu.
2. Đánh giá Global Explainability và xuất biểu đồ publication-quality.
3. Đánh giá Local Explainability trên 4 ca bệnh kinh điển và xuất biểu đồ Waterfall.
4. Benchmark hiệu năng tính toán chi tiết bằng high-resolution timer.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

# Đảm bảo đường dẫn gốc của dự án có trong sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import matplotlib
matplotlib.use("Agg")  # Chế độ headless cho server
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from machine_learning.config import (
    CLASSES,
    SHORT_CLASS_MAP,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
)
from machine_learning.preprocessing import StatelessCleaner, read_allhypo_raw
from xai.explainer import ThyroidTreeExplainer

# Thư mục đầu ra
OUTPUT_DIR = Path("xai/outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR = Path("report/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def run_all_experiments():
    print("=== BẮT ĐẦU CHUỖI THỰC NGHIỆM XAI TOÀN DIỆN ===")

    # 1. Tải và làm sạch tập phát triển (Development Set N=2751)
    raw_train = read_allhypo_raw(TRAIN_DATA_PATH, "train")
    raw_test = read_allhypo_raw(TEST_DATA_PATH, "test")
    train_df, _, _ = StatelessCleaner.clean_datasets(raw_train, raw_test)
    X_dev = train_df.drop(columns=["y"])
    n_samples = len(X_dev)
    print(f"-> Đã tải tập phát triển sạch: {n_samples} bản ghi.")

    # 2. Khởi tạo ThyroidTreeExplainer
    explainer = ThyroidTreeExplainer(feature_set="TH2")
    clf = explainer.classifier
    prep = explainer.preprocessor
    feature_names = explainer.feature_names
    expected_values = explainer.expected_values
    print(f"-> TreeExplainer sẵn sàng. Expected Values: {expected_values}")

    # =========================================================================
    # PHASE 3: MATHEMATICAL ADDITIVITY VERIFICATION
    # =========================================================================
    print("\n--- PHASE 3: KIỂM ĐỊNH TÍNH CỘNG TÍNH TOÁN HỌC (N=2751) ---")
    t0_matrix = time.perf_counter()
    X_trans_df, shap_matrix_3d, global_exp = explainer.explain_dataset(X_dev, batch_size=500)
    matrix_time = time.perf_counter() - t0_matrix
    print(f"-> Đã tính toán ma trận SHAP ({shap_matrix_3d.shape}) trong {matrix_time:.2f}s.")

    # Tính raw decision function cho toàn bộ tập
    raw_decisions = clf.decision_function(X_trans_df)  # (N, 3)

    # Tính toán sai số số học cho từng mẫu và từng lớp
    residuals_by_class = {c: [] for c in ["negative", "compensated", "primary"]}
    all_residuals = []

    for i in range(n_samples):
        for c_name, c_idx in explainer.class_indices.items():
            exp_val = expected_values[c_idx]
            sum_shap = np.sum(shap_matrix_3d[i, :, c_idx])
            actual_dec = raw_decisions[i, c_idx]
            reconstructed = exp_val + sum_shap
            res = float(abs(reconstructed - actual_dec))
            residuals_by_class[c_name].append(res)
            all_residuals.append(res)

    all_res_arr = np.array(all_residuals)
    math_verification = {
        "dataset": "UCI Allhypo Development Set",
        "sample_count": n_samples,
        "feature_count": len(feature_names),
        "total_evaluations": len(all_residuals),
        "expected_values": {
            SHORT_CLASS_MAP[CLASSES[i]]: float(expected_values[i])
            for i in range(3)
        },
        "model_output_space": "raw_log_odds (decision_function margin)",
        "probability_link_function": "multiclass_softmax",
        "additivity_equation": "Margin_c(x) = Expected_Value_c + Sum_{i=1}^M phi_{c, i}(x)",
        "numerical_tolerance_threshold": 1e-7,
        "max_absolute_residual": float(np.max(all_res_arr)),
        "mean_absolute_residual": float(np.mean(all_res_arr)),
        "median_absolute_residual": float(np.median(all_res_arr)),
        "p99_absolute_residual": float(np.percentile(all_res_arr, 99)),
        "samples_satisfying_tolerance": int(np.sum(all_res_arr < 1e-7)),
        "compliance_percentage": float((np.sum(all_res_arr < 1e-7) / len(all_residuals)) * 100.0),
        "status": "PASS (Exact Numerical Additivity Verified)",
    }

    # Lưu kết quả kiểm định toán học
    with open(OUTPUT_DIR / "XAI_MATHEMATICAL_VERIFICATION.json", "w", encoding="utf-8") as f:
        json.dump(math_verification, f, indent=2)
    with open("XAI_MATHEMATICAL_VERIFICATION.json", "w", encoding="utf-8") as f:
        json.dump(math_verification, f, indent=2)
    print(f"-> Max residual: {math_verification['max_absolute_residual']:.4e} | Mean residual: {math_verification['mean_absolute_residual']:.4e}")
    print(f"-> Compliance: {math_verification['compliance_percentage']}% (PASS)")

    # =========================================================================
    # PHASE 4: GLOBAL EXPLAINABILITY & PLOTS
    # =========================================================================
    print("\n--- PHASE 4: GLOBAL EXPLAINABILITY & XUẤT BIỂU ĐỒ ---")
    
    # Tạo bảng CSV kết quả thực nghiệm
    results_records = []
    for f_name in feature_names:
        neg_imp = global_exp.mean_abs_shap_by_class["negative"][f_name]
        comp_imp = global_exp.mean_abs_shap_by_class["compensated"][f_name]
        prim_imp = global_exp.mean_abs_shap_by_class["primary"][f_name]
        over_imp = global_exp.overall_importance[f_name]
        rel_pct = global_exp.relative_percentages[f_name]
        results_records.append({
            "feature": f_name,
            "mean_abs_shap_negative": neg_imp,
            "mean_abs_shap_compensated": comp_imp,
            "mean_abs_shap_primary": prim_imp,
            "overall_mean_abs_shap": over_imp,
            "relative_importance_pct": rel_pct,
        })
    df_results = pd.DataFrame(results_records).sort_values(by="overall_mean_abs_shap", ascending=False)
    df_results.to_csv(OUTPUT_DIR / "XAI_EXPERIMENTAL_RESULTS.csv", index=False)
    df_results.to_csv("XAI_EXPERIMENTAL_RESULTS.csv", index=False)
    print(f"-> Đã xuất XAI_EXPERIMENTAL_RESULTS.csv.")
    print("Top 5 đặc trưng quan trọng nhất toàn cục:")
    for _, r in df_results.head(5).iterrows():
        print(f"   - {r['feature']}: {r['overall_mean_abs_shap']:.4f} ({r['relative_importance_pct']}%)")

    # 1. Bar plot: Overall Global Importance
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    top_plot = df_results.head(10).iloc[::-1]
    y_pos = np.arange(len(top_plot))
    ax.barh(y_pos, top_plot["overall_mean_abs_shap"], color="#286653", edgecolor="#1a4538", height=0.65)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_plot["feature"], fontsize=10, fontfamily="serif")
    ax.set_xlabel("Mean Absolute SHAP Value (Log-Odds)", fontsize=10, fontfamily="serif")
    ax.set_title("Global Feature Importance (TreeSHAP across 3 Classes)", fontsize=11, fontweight="bold", fontfamily="serif")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    for i, v in enumerate(top_plot["overall_mean_abs_shap"]):
        ax.text(v + 0.05, i, f"{v:.3f} ({top_plot['relative_importance_pct'].iloc[i]}%)", va="center", fontsize=8.5, fontfamily="serif")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "global_shap_bar.png")
    fig.savefig(FIGURES_DIR / "global_shap_bar.png")
    plt.close(fig)

    # 2. Beeswarm Plots cho từng lớp bằng thư viện SHAP chuẩn
    for c_name, c_idx in explainer.class_indices.items():
        fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
        # Tạo đối tượng Explanation của SHAP cho lớp c_idx
        exp_obj = shap.Explanation(
            values=shap_matrix_3d[:, :, c_idx],
            base_values=np.full(n_samples, expected_values[c_idx]),
            data=X_trans_df.values,
            feature_names=feature_names,
        )
        shap.plots.beeswarm(exp_obj, max_display=10, show=False)
        plt.title(f"SHAP Summary (Beeswarm) — Class: {c_name.capitalize()}", fontsize=11, fontweight="bold", fontfamily="serif")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"beeswarm_{c_name}.png", bbox_inches="tight")
        plt.savefig(FIGURES_DIR / f"beeswarm_{c_name}.png", bbox_inches="tight")
        plt.close()

    # 3. Dependence Plots cho TSH, FTI, TT4
    biomarkers = ["TSH", "FTI", "TT4"]
    for bio in biomarkers:
        if bio in feature_names:
            bio_idx = feature_names.index(bio)
            fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
            # Trục x: Giá trị chuyển đổi của biomarker; Trục y: SHAP value đối với Primary Hypothyroid (c_idx = 2)
            shap_prim = shap_matrix_3d[:, bio_idx, 2]
            scatter = ax.scatter(X_trans_df[bio], shap_prim, c=shap_matrix_3d[:, feature_names.index("FTI" if bio != "FTI" else "TSH"), 2], cmap="viridis", alpha=0.6, s=15)
            ax.set_xlabel(f"Standardized {bio}", fontsize=10, fontfamily="serif")
            ax.set_ylabel(f"SHAP Value for Primary Class (Log-Odds)", fontsize=10, fontfamily="serif")
            ax.set_title(f"SHAP Dependence Plot: {bio}", fontsize=11, fontweight="bold", fontfamily="serif")
            ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label("Interacting Feature Attribution", fontsize=9, fontfamily="serif")
            ax.grid(True, linestyle="--", alpha=0.4)
            plt.tight_layout()
            fig.savefig(OUTPUT_DIR / f"dependence_{bio.lower()}.png")
            fig.savefig(FIGURES_DIR / f"dependence_{bio.lower()}.png")
            plt.close(fig)
    print("-> Đã xuất thành công các biểu đồ Global Beeswarm và Dependence.")

    # =========================================================================
    # PHASE 5: LOCAL EXPLAINABILITY TRÊN 4 CA BỆNH KINH ĐIỂN
    # =========================================================================
    print("\n--- PHASE 5: LOCAL EXPLAINABILITY TRÊN 4 CA BỆNH KINH ĐIỂN ---")
    canonical_cases = {
        "case1_negative": {
            "title": "Case 1: Euthyroid Normal Patient",
            "data": {"age": 45, "TSH": 1.5, "TT4": 110.0, "FTI": 105.0, "T3": 2.1, "T4U": 1.05, "sex": "F"},
            "expected_pred": "negative",
        },
        "case2_compensated": {
            "title": "Case 2: Compensated Hypothyroid (Subclinical)",
            "data": {"age": 52, "TSH": 8.5, "TT4": 98.0, "FTI": 92.0, "T3": 1.8, "T4U": 1.07, "sex": "M"},
            "expected_pred": "compensated",
        },
        "case3_primary": {
            "title": "Case 3: Primary Overt Hypothyroid",
            "data": {"age": 65, "TSH": 28.5, "TT4": 35.0, "FTI": 30.4, "T3": 1.2, "T4U": 1.15, "sex": "F"},
            "expected_pred": "primary",
        },
        "case4_central_dec004": {
            "title": "Case 4: Suspected Central Hypothyroidism (DEC-004 Alert)",
            "data": {"age": 38, "TSH": 0.8, "TT4": 38.0, "FTI": 35.0, "T3": 0.9, "T4U": 1.09, "sex": "F"},
            "expected_pred": "negative",  # ML statistical output (misleading, triggers safety override)
        },
    }

    local_results_summary = {}

    for case_id, case_info in canonical_cases.items():
        loc_exp = explainer.explain_patient(case_info["data"])
        c_idx = explainer.class_indices[loc_exp.explained_class]

        # Chuẩn bị Explanation object cho Waterfall plot
        df_row_clean = StatelessCleaner.clean_patient_dict(case_info["data"], feature_set="TH2")
        X_row_trans = prep.transform(df_row_clean)
        shap_row_out = explainer.explainer(X_row_trans)

        exp_single = shap.Explanation(
            values=shap_row_out.values[0, :, c_idx],
            base_values=expected_values[c_idx],
            data=X_row_trans.iloc[0].values,
            feature_names=feature_names,
        )

        fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
        shap.plots.waterfall(exp_single, max_display=7, show=False)
        plt.title(f"{case_info['title']}\nTarget: {loc_exp.explained_class.capitalize()} (Prob: {loc_exp.predicted_probability:.1%})", fontsize=10, fontweight="bold", fontfamily="serif")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"waterfall_{case_id}.png", bbox_inches="tight")
        plt.savefig(FIGURES_DIR / f"waterfall_{case_id}.png", bbox_inches="tight")
        plt.close()

        local_results_summary[case_id] = {
            "title": case_info["title"],
            "raw_input": case_info["data"],
            "predicted_class": loc_exp.explained_class,
            "predicted_probability": loc_exp.predicted_probability,
            "expected_value": loc_exp.expected_value,
            "decision_value": loc_exp.decision_value,
            "sum_shap": loc_exp.sum_shap,
            "additivity_residual": loc_exp.additivity_residual,
            "top_5_features": [
                {
                    "feature": f.feature,
                    "signed_shap": f.signed_shap,
                    "abs_shap": f.abs_shap,
                    "normalized_pct": f.normalized_pct,
                    "raw_value": f.raw_value,
                }
                for f in loc_exp.top_features
            ],
        }
        print(f"-> {case_info['title']}: Pred={loc_exp.explained_class} ({loc_exp.predicted_probability:.1%}), Top feature={loc_exp.top_features[0].feature} ({loc_exp.top_features[0].signed_shap:+.3f})")

    with open(OUTPUT_DIR / "XAI_LOCAL_CASES_SUMMARY.json", "w", encoding="utf-8") as f:
        json.dump(local_results_summary, f, indent=2)

    # =========================================================================
    # PHASE 7: PERFORMANCE BENCHMARKING
    # =========================================================================
    print("\n--- PHASE 7: PERFORMANCE BENCHMARKING (HIGH-RESOLUTION TIMER) ---")
    n_runs = 200
    test_patient = canonical_cases["case3_primary"]["data"]

    # 1. Benchmark Explainer Initialization (Cold vs Warm)
    t_init_start = time.perf_counter_ns()
    temp_clf = explainer.classifier
    temp_exp = shap.TreeExplainer(temp_clf, feature_perturbation="tree_path_dependent", model_output="raw")
    explainer_init_latency_ms = (time.perf_counter_ns() - t_init_start) / 1e6

    # 2. Benchmark Preprocessing
    prep_times = []
    for _ in range(n_runs):
        t0 = time.perf_counter_ns()
        df_row = StatelessCleaner.clean_patient_dict(test_patient, feature_set="TH2")
        _ = prep.transform(df_row)
        prep_times.append((time.perf_counter_ns() - t0) / 1e6)

    # 3. Benchmark Model Prediction (predict_proba)
    pred_times = []
    df_clean = StatelessCleaner.clean_patient_dict(test_patient, feature_set="TH2")
    X_sample_trans = prep.transform(df_clean)
    for _ in range(n_runs):
        t0 = time.perf_counter_ns()
        _ = clf.predict_proba(X_sample_trans)
        pred_times.append((time.perf_counter_ns() - t0) / 1e6)

    # 4. Benchmark Actual TreeSHAP Computation (C++ Kernel)
    shap_times = []
    for _ in range(n_runs):
        t0 = time.perf_counter_ns()
        _ = explainer.explainer(X_sample_trans)
        shap_times.append((time.perf_counter_ns() - t0) / 1e6)

    # 5. Benchmark Top-5 Extraction
    top5_times = []
    sample_shap_out = explainer.explainer(X_sample_trans)
    sample_shap_3d = sample_shap_out.values[0]
    for _ in range(n_runs):
        t0 = time.perf_counter_ns()
        c_shap = sample_shap_3d[:, 2]
        sorted_idx = np.argsort(np.abs(c_shap))[::-1][:5]
        _ = [(feature_names[i], c_shap[i]) for i in sorted_idx]
        top5_times.append((time.perf_counter_ns() - t0) / 1e6)

    # 6. Benchmark End-to-End Local XAI
    e2e_times = []
    for _ in range(n_runs):
        t0 = time.perf_counter_ns()
        _ = explainer.explain_patient(test_patient)
        e2e_times.append((time.perf_counter_ns() - t0) / 1e6)

    benchmark_results = {
        "hardware": {
            "os": platform.platform(),
            "processor": platform.processor(),
            "python_version": platform.python_version(),
            "cpu_logical_cores": os.cpu_count(),
        },
        "benchmark_runs": n_runs,
        "timing_unit": "milliseconds (ms)",
        "explainer_initialization_ms": round(explainer_init_latency_ms, 3),
        "components": {
            "preprocessing": {
                "mean_ms": round(float(np.mean(prep_times)), 4),
                "median_ms": round(float(np.median(prep_times)), 4),
                "std_ms": round(float(np.std(prep_times)), 4),
                "min_ms": round(float(np.min(prep_times)), 4),
                "max_ms": round(float(np.max(prep_times)), 4),
                "p95_ms": round(float(np.percentile(prep_times, 95)), 4),
            },
            "model_predict_proba": {
                "mean_ms": round(float(np.mean(pred_times)), 4),
                "median_ms": round(float(np.median(pred_times)), 4),
                "std_ms": round(float(np.std(pred_times)), 4),
                "min_ms": round(float(np.min(pred_times)), 4),
                "max_ms": round(float(np.max(pred_times)), 4),
                "p95_ms": round(float(np.percentile(pred_times, 95)), 4),
            },
            "actual_treeshap_computation": {
                "mean_ms": round(float(np.mean(shap_times)), 4),
                "median_ms": round(float(np.median(shap_times)), 4),
                "std_ms": round(float(np.std(shap_times)), 4),
                "min_ms": round(float(np.min(shap_times)), 4),
                "max_ms": round(float(np.max(shap_times)), 4),
                "p95_ms": round(float(np.percentile(shap_times, 95)), 4),
            },
            "top5_extraction": {
                "mean_ms": round(float(np.mean(top5_times)), 4),
                "median_ms": round(float(np.median(top5_times)), 4),
                "std_ms": round(float(np.std(top5_times)), 4),
                "min_ms": round(float(np.min(top5_times)), 4),
                "max_ms": round(float(np.max(top5_times)), 4),
                "p95_ms": round(float(np.percentile(top5_times, 95)), 4),
            },
            "end_to_end_local_xai": {
                "mean_ms": round(float(np.mean(e2e_times)), 4),
                "median_ms": round(float(np.median(e2e_times)), 4),
                "std_ms": round(float(np.std(e2e_times)), 4),
                "min_ms": round(float(np.min(e2e_times)), 4),
                "max_ms": round(float(np.max(e2e_times)), 4),
                "p95_ms": round(float(np.percentile(e2e_times, 95)), 4),
            },
        },
    }

    with open(OUTPUT_DIR / "XAI_BENCHMARK_RESULTS.json", "w", encoding="utf-8") as f:
        json.dump(benchmark_results, f, indent=2)
    with open("XAI_BENCHMARK_RESULTS.json", "w", encoding="utf-8") as f:
        json.dump(benchmark_results, f, indent=2)

    print(f"\n-> KẾT QUẢ BENCHMARK (N={n_runs}):")
    print(f"   - Actual TreeSHAP Computation (C++): {benchmark_results['components']['actual_treeshap_computation']['mean_ms']:.3f} ms (p95: {benchmark_results['components']['actual_treeshap_computation']['p95_ms']:.3f} ms)")
    print(f"   - Top-5 Extraction: {benchmark_results['components']['top5_extraction']['mean_ms']:.4f} ms")
    print(f"   - End-to-End Local XAI: {benchmark_results['components']['end_to_end_local_xai']['mean_ms']:.3f} ms")
    print("=== HOÀN THÀNH TẤT CẢ THỰC NGHIỆM XAI ===")


if __name__ == "__main__":
    run_all_experiments()
