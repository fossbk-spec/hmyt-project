"""
One-command End-to-End Pipeline Runner (ADNI Baseline CN / MCI / AD)
====================================================================
Chạy toàn bộ quy trình tái lập từ dữ liệu gốc ADNIMERGE2 (.rda/.csv) đến
tất cả bảng kết quả CSV/JSON và biểu đồ trong `report/results/`:
  1. Build cohort baseline (N=3,485, 33 cột) -> `<work-dir>/adni_baseline_cn_mci_ad.csv`
  2. Feature audit & Patient-level stratified split (70/15/15 theo RID + assert)
  3. Imputation comparison (15% masking trên Val: Mean / KNN-5 / MICE)
  4. Baseline models (LR + RF, main vs MMSE/CDR leakage ablation)
  5. Milestone 3: 4 Ablation Studies + Proposed Benchmark trên Val (523 ca)
  6. Milestone 4: Mở khóa Test (523 ca), Calibration (CITL/Slope/Brier),
     1.000x Bootstrap 95% CI, TreeSHAP & biểu đồ

Ví dụ chạy một lệnh từ thư mục `submissions/sa_sut_tri_tue_nhom04/`:
    python src/run_all.py --adni-dir <path_to_ADNIMERGE2_data> --out-dir results
"""

import argparse
import json
import os
import sys
import tempfile
import time
import warnings

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

warnings.filterwarnings("ignore")

SRC_ROOT = os.path.dirname(os.path.abspath(__file__))
SUB_ROOT = os.path.dirname(SRC_ROOT)
for _p in (SRC_ROOT, os.path.join(SRC_ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.build_cohort import build_baseline_cohort
from src.m2_feature_selection import load_and_prep, get_feature_subsets, TARGET_COL
from src.m2_split import patient_level_split, assert_no_rid_overlap, print_split_table, save_split
from src.m2_imputation_comparison import run_imputation_comparison, add_protocol_indicators
import src.m2_baseline as m2_base
from src.m2_pipeline import NUMERIC_FEATURES, CATEGORICAL_FEATURES
from src.m3_ablation import (
    run_ablation_imputation,
    run_ablation_modalities,
    run_ablation_indicators,
    run_ablation_imbalance,
    run_proposed_benchmark,
)
from src.m3_tracking import ExperimentTracker
from src.m4_evaluation import (
    evaluate_models_on_test_set,
    export_calibration_summary_table,
    generate_evaluation_plots,
    run_shap_analysis,
)


def main():
    parser = argparse.ArgumentParser(description="Chạy toàn bộ pipeline M1 -> M4 bằng một lệnh.")
    parser.add_argument("--adni-dir", default=None, help="Thư mục chứa các file .rda/.csv của ADNIMERGE2")
    parser.add_argument("--data-path", default=None, help="Đường dẫn file adni_baseline_cn_mci_ad.csv nếu đã tạo sẵn")
    parser.add_argument("--out-dir", default=os.path.join(SUB_ROOT, "results"), help="Thư mục lưu kết quả tổng hợp (KHÔNG chứa dữ liệu bệnh nhân)")
    parser.add_argument("--work-dir", default=None, help="Thư mục tạm ngoài repo để lưu CSV cohort/split trung gian")
    parser.add_argument("--skip-shap-plots", action="store_true", help="Bỏ qua bước xuất đồ thị SHAP")
    args = parser.parse_args()

    t0 = time.time()
    cleanup_tmp = False
    work_dir = args.work_dir
    if work_dir is None:
        work_dir = tempfile.mkdtemp(prefix="hmyt_nhom04_")
        cleanup_tmp = True
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Data preparation
    if args.data_path and os.path.exists(args.data_path):
        cohort_csv = args.data_path
        print(f"▶ Dùng file cohort sẵn có: {cohort_csv}")
    elif args.adni_dir:
        cohort_csv = os.path.join(work_dir, "adni_baseline_cn_mci_ad.csv")
        build_baseline_cohort(args.adni_dir, cohort_csv)
    else:
        raise ValueError("Cần truyền --adni-dir hoặc --data-path.")

    # 2. M2: Feature audit & Patient-level split
    df = load_and_prep(cohort_csv)
    X_main, X_leak, y, rids = get_feature_subsets(df)
    split_dict = patient_level_split(df)
    assert_no_rid_overlap(df, split_dict)
    print_split_table(df, split_dict)
    split_path = os.path.join(work_dir, "split_indices.json")
    save_split(split_dict, split_path)

    # 3. M2: Imputation comparison (15% masking on Val)
    df_ind = add_protocol_indicators(df)
    imp_df = run_imputation_comparison(df_ind, split_dict)
    imp_df.to_csv(os.path.join(args.out_dir, "m2_imputation_comparison.csv"), index=False)

    # 4. M2: Baseline LR/RF (main vs leakage ablation)
    m2_base.RESULTS_DIR = os.path.join(work_dir, "baseline_results")
    m2_base.PLOTS_DIR = os.path.join(work_dir, "baseline_results", "plots")
    m2_base_results = m2_base.run_baseline(df_ind, split_dict)
    m2_base.print_comparison_table(m2_base_results)
    with open(os.path.join(args.out_dir, "m2_baseline_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(m2_base_results, f, indent=2, ensure_ascii=False)

    # 5. M3: 4 Ablation Studies + Proposed Benchmark on Validation
    df_train = df_ind.iloc[split_dict["train"]].reset_index(drop=True)
    df_val = df_ind.iloc[split_dict["val"]].reset_index(drop=True)
    df_test = df_ind.iloc[split_dict["test"]].reset_index(drop=True)

    base_num = [c for c in NUMERIC_FEATURES if c in df_ind.columns]
    ind_num = list(base_num)
    for c in ["Composite_Language_missing_indicator", "Composite_Visuospatial_missing_indicator"]:
        if c in df_ind.columns and c not in ind_num:
            ind_num.append(c)
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df_ind.columns]

    tracker = ExperimentTracker(log_dir=os.path.join(work_dir, "tb_logs"), exp_name="run_all")
    ab1 = run_ablation_imputation(df_train, df_val, base_num, cat_cols, tracker=tracker)
    ab2 = run_ablation_modalities(df_train, df_val, tracker=tracker)
    ab3 = run_ablation_indicators(df_train, df_val, ind_num, cat_cols, tracker=tracker)
    ab4 = run_ablation_imbalance(df_train, df_val, base_num, cat_cols, tracker=tracker)
    bench, _ = run_proposed_benchmark(df_train, df_val, ind_num, cat_cols, tracker=tracker)
    tracker.close()

    ab1.to_csv(os.path.join(args.out_dir, "ablation_1_imputation.csv"), index=False)
    ab2.to_csv(os.path.join(args.out_dir, "ablation_2_modalities.csv"), index=False)
    ab3.to_csv(os.path.join(args.out_dir, "ablation_3_indicators.csv"), index=False)
    ab4.to_csv(os.path.join(args.out_dir, "ablation_4_imbalance.csv"), index=False)
    bench.to_csv(os.path.join(args.out_dir, "m3_val_benchmark.csv"), index=False)

    # 6. M4: Test Evaluation (locked until here), Calibration, 1000x Bootstrap CI, TreeSHAP
    df_val_res, df_test_res, df_ci_combined, fitted_pipes, test_preds = evaluate_models_on_test_set(
        df_train, df_val, df_test, ind_num, cat_cols, out_dir=args.out_dir
    )
    cal_csv = os.path.join(args.out_dir, "test_calibration_ci_1000.csv")
    export_calibration_summary_table(df_ci_combined, cal_csv)
    generate_evaluation_plots(df_test[TARGET_COL], df_val_res, df_test_res, df_ci_combined, test_preds, out_dir=args.out_dir)

    if not args.skip_shap_plots:
        run_shap_analysis(fitted_pipes["lightgbm"], df_train, df_test, ind_num, cat_cols, out_dir=args.out_dir)

    elapsed = round(time.time() - t0, 2)
    run_meta = {
        "python_version": sys.version.split()[0],
        "seed": 42,
        "elapsed_seconds": elapsed,
        "n_train": int(len(df_train)),
        "n_val": int(len(df_val)),
        "n_test": int(len(df_test)),
        "n_numeric_features_with_indicators": int(len(ind_num)),
        "n_categorical_features": int(len(cat_cols)),
    }
    with open(os.path.join(args.out_dir, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2, ensure_ascii=False)

    print(f"\n✅ HOÀN TẤT TOÀN BỘ PIPELINE M1→M4 trong {elapsed}s — Kết quả lưu tại: {args.out_dir}")
    if cleanup_tmp:
        import shutil
        shutil.rmtree(work_dir, ignore_errors=True)
        print(f"✓ Đã dọn thư mục tạm chứa dữ liệu bệnh nhân: {work_dir}")


if __name__ == "__main__":
    main()
