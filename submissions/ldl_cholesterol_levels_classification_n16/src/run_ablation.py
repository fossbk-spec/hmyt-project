
import argparse
import os

import sys
import matplotlib
if "ipykernel" not in sys.modules:      # script/terminal: ghi file; notebook: hiện ảnh trực tiếp
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

import importlib
import ldl_common as lc
importlib.reload(lc)   # luôn nạp ldl_common.py mới nhất
from run_analysis import save_overall_calibration


def get_scenario_cols(all_cols, sc):
    """Lọc đặc trưng chính xác cho từng kịch bản A, B, C."""
    tc_prefixes = getattr(lc, 'TC_PREFIX', ('LBXTC', 'LBDTC', 'LBXSCH', 'LBDSCH'))
    hdl_prefixes = getattr(lc, 'HDL_PREFIX', ('LBDHDD', 'LBDHDI'))
    tg_prefixes = getattr(lc, 'TG_PREFIX', ('LBXTLG', 'LBDTLG', 'LBXSTR', 'LBDSTR'))
    all_lipid_prefixes = tc_prefixes + hdl_prefixes + tg_prefixes

    if sc == 'A':
        return list(all_cols)
    elif sc == 'B':
        return [c for c in all_cols if not c.startswith(tg_prefixes)]
    elif sc == 'C':
        return [c for c in all_cols if not c.startswith(all_lipid_prefixes)]
    else:
        raise ValueError(f"Kịch bản không hợp lệ: {sc}")


def save_confusion_matrix(y_true, y_pred, out_dir, scenario, model_name):
    """Vẽ và lưu ma trận nhầm lẫn dạng CSV và PNG vào thư mục báo cáo."""
    labels = getattr(lc, 'CLASS_NAMES', ['Optimal', 'Near optimal', 'Borderline high', 'High', 'Very high'])
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    safe_name = model_name.replace(' ', '_')

    # 1. Lưu bảng CSV số liệu
    cm_df = pd.DataFrame(
        cm,
        index=[f'True: {l}' for l in labels],
        columns=[f'Pred: {l}' for l in labels]
    )
    csv_path = os.path.join(out_dir, f'cm_{scenario}_{safe_name}.csv')
    cm_df.to_csv(csv_path)
    print(f'  [lưu CSV] {os.path.abspath(csv_path)}')

    # 2. Vẽ và lưu biểu đồ PNG
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap='Blues', values_format='d', xticks_rotation=25, colorbar=False)
    ax.set_title(f'Confusion Matrix - Scenario {scenario} ({model_name})', fontsize=11, fontweight='bold')
    plt.tight_layout()
    png_path = os.path.join(out_dir, f'cm_{scenario}_{safe_name}.png')
    plt.savefig(png_path, dpi=200)
    plt.close(fig)
    lc.md_image(png_path, f'Confusion matrix - Kịch bản {scenario} ({model_name})')


def run_scenarios(ds, split, scenarios, model_names, skip_tabnet, n_boot, out_dir):
    X_train_all, X_test_all, y_train, y_test = split
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=lc.RANDOM_STATE)
    boot_idx = lc.stratified_bootstrap_indices(y_test, n_boot)
    k_nb = lc.smote_k(y_train)
    rows, preds = [], {}
    cm_by_sc = {}
    probas_by_sc = {}
    sc_desc = {
        'A': 'Đầy đủ (Lipid + Non-invasive)',
        'B': 'Non-invasive + TC/HDL (không TG)',
        'C': 'Chỉ Non-invasive (không lipid)'
    }

    for sc in scenarios:
        cols = get_scenario_cols(X_train_all.columns, sc)
        Xtr, Xte = X_train_all[cols], X_test_all[cols]
        desc = getattr(lc, 'SCENARIOS', {}).get(sc, {}).get('desc', sc_desc.get(sc, sc))
        print('\n' + '=' * 70)
        print(f'  SCENARIO {sc}: {desc}  ({len(cols)} đặc trưng đầu vào)')
        print('=' * 70)
        print(f"  Đặc trưng đầu vào ({len(cols)}): {', '.join(cols[:40])}{' ...' if len(cols) > 40 else ''}")


        for name, clf in lc.make_models(include=model_names, skip_tabnet=skip_tabnet).items():
            clf = lc.tune_model(name, clf, Xtr, y_train, k_nb)
            row, yp, proba, _ = lc.evaluate_model(name, clf, Xtr, y_train, Xte, y_test, cv, k_nb, boot_idx=boot_idx)
            if proba is not None:
                probas_by_sc.setdefault(sc, {})[name] = np.asarray(proba)
            rows.append({'Scenario': sc, **row})
            preds[(sc, name)] = yp
            cm_by_sc.setdefault(sc, {})[name] = yp
            save_confusion_matrix(y_test, yp, out_dir, sc, name)    # vẫn lưu CSV + PNG vào reports/ablation

        # Ma trận nhầm lẫn của kịch bản này: hiện thêm 1 lưới hình trong output
        if cm_by_sc.get(sc):
            lc.show_confusion_grid(y_test, cm_by_sc[sc], title=f"Ma trận nhầm lẫn - Kịch bản {sc}")
            # Calibration chung cho kịch bản này (A đã có ở run_analysis nên bỏ qua)
        if sc != 'A' and probas_by_sc.get(sc):
            save_overall_calibration(y_test, probas_by_sc[sc], out_dir, sc)

    return pd.DataFrame(rows), preds, (y_test, boot_idx)


def wide_table(res, scenarios=('A', 'B', 'C')):
    wide = pd.DataFrame(index=pd.unique(res['Model']))
    for sc in scenarios:
        s = res[res.Scenario == sc].set_index('Model')
        wide[f'CV F1 {sc}'] = s['CV macro-F1']
    for sc in scenarios:
        s = res[res.Scenario == sc].set_index('Model')
        wide[f'Acc {sc}'] = s['Test accuracy']
    return wide.rename_axis('Model')





# ---------------------------------------------------------------------
# Phân tích độ nhạy
# ---------------------------------------------------------------------
def light_eval(pipe, Xtr, ytr, Xte, yte):
    pipe.fit(Xtr, ytr)
    yp = np.asarray(pipe.predict(Xte)).ravel()
    return {'Test accuracy': accuracy_score(yte, yp), 'Test macro-F1': lc.macro_f1(yte, yp),
            'Test balanced-acc': balanced_accuracy_score(yte, yp), 'Test QWK': lc.qwk(yte, yp)}


def sens_merge_classes(X_train_all, X_test_all, y_train, y_test, scenarios, models, k_nb):
    """Gộp High + Very high (4 lớp)."""
    y4_tr, y4_te = np.minimum(y_train, 3), np.minimum(y_test, 3)
    rows = []
    for sc in scenarios:
        cols = get_scenario_cols(X_train_all.columns, sc)
        for name, clf in models.items():
            r = light_eval(lc.build_pipeline(clone(clf), k_neighbors=k_nb), X_train_all[cols], y4_tr,
                           X_test_all[cols], y4_te)
            rows.append({'analysis': '4 lớp (High+Very high)', 'Scenario': sc, 'Model': name, **r})
            print(f'  [4-class {sc}] {name}: macro-F1 {r["Test macro-F1"]:.4f}')
    return pd.DataFrame(rows)


def sens_imbalance(X_train_all, X_test_all, y_train, y_test, scenarios, k_nb, names):
    """Không cân bằng vs SMOTE vs class_weight (class_weight chỉ áp dụng cho RF, CatBoost)."""
    rows = []
    for sc in scenarios:
        cols = get_scenario_cols(X_train_all.columns, sc)
        Xtr, Xte = X_train_all[cols], X_test_all[cols]
        for strategy in ['none', 'smote', 'class_weight']:
            cw = 'balanced' if strategy == 'class_weight' else None
            models = lc.make_models(class_weight=cw, include=names, skip_tabnet=True)
            for name, clf in models.items():
                if strategy == 'class_weight' and name not in ('Random Forest', 'CatBoost'):
                    continue
                imb = 'smote' if strategy == 'smote' else 'none'
                r = light_eval(lc.build_pipeline(clf, k_neighbors=k_nb, imbalance=imb), Xtr, y_train, Xte, y_test)
                rows.append({'analysis': 'imbalance', 'strategy': strategy, 'Scenario': sc, 'Model': name, **r})
                print(f'  [{strategy} | {sc}] {name}: macro-F1 {r["Test macro-F1"]:.4f}')
    return pd.DataFrame(rows)


def sens_regression_threshold(X_train_all, X_test_all, y_train, y_test, ldl_train, scenarios):
    """Hồi quy LDL liên tục rồi cắt ngưỡng ATP III so với phân loại trực tiếp."""
    rows = []
    regs = {'Ridge': Ridge(alpha=1.0), 'Random Forest Regressor': RandomForestRegressor(
        n_estimators=300, random_state=lc.RANDOM_STATE, n_jobs=1)}
    for sc in scenarios:
        cols = get_scenario_cols(X_train_all.columns, sc)
        sel = Pipeline(lc.selection_steps()).fit(X_train_all[cols], y_train)
        Ztr, Zte = sel.transform(X_train_all[cols]), sel.transform(X_test_all[cols])
        for name, reg in regs.items():
            reg = clone(reg).fit(Ztr, ldl_train)
            yp = lc.label_from_ldl(reg.predict(Zte))
            rows.append({'analysis': 'hồi quy rồi cắt ngưỡng', 'Scenario': sc, 'Model': name,
                         'Test accuracy': accuracy_score(y_test, yp), 'Test macro-F1': lc.macro_f1(y_test, yp),
                         'Test balanced-acc': balanced_accuracy_score(y_test, yp), 'Test QWK': lc.qwk(y_test, yp)})
            print(f'  [regression {sc}] {name}: macro-F1 {rows[-1]["Test macro-F1"]:.4f}')
    return pd.DataFrame(rows)


def sens_biopro(merged, biopro_cols, scenarios, names):
    """Thêm khối BIOPRO."""
    ds2 = lc.build_dataset(merged, biopro_cols, use_biopro=True)
    X_tr, X_te, y_tr, y_te = lc.split_data(ds2)
    k_nb = lc.smote_k(y_tr)
    rows = []
    for sc in scenarios:
        cols = get_scenario_cols(X_tr.columns, sc)
        for name, clf in lc.make_models(include=names, skip_tabnet=True).items():
            r = light_eval(lc.build_pipeline(clone(clf), k_neighbors=k_nb), X_tr[cols], y_tr, X_te[cols], y_te)
            rows.append({'analysis': '+BIOPRO', 'Scenario': sc, 'n_input_features': len(cols), 'Model': name, **r})
            print(f'  [+BIOPRO {sc}] {name} ({len(cols)} cột): macro-F1 {r["Test macro-F1"]:.4f}')
    return pd.DataFrame(rows)


def sens_preproc_ablation(X_train_all, X_test_all, y_train, y_test, scenarios, k_nb, names):
    """Bớt từng bước tiền xử lý/chọn lọc: corr, VIF, kbest, embedded."""
    variants = {'full (VERSION 4)': {}, 'no corr': {'use_corr': False}, 'no VIF': {'use_vif': False},
                'no kbest': {'use_kbest': False}, 'no embedded': {'use_embedded': False}}
    rows = []
    for sc in scenarios:
        cols = get_scenario_cols(X_train_all.columns, sc)
        for vname, kw in variants.items():
            for name, clf in lc.make_models(include=names, skip_tabnet=True).items():
                pipe = lc.build_pipeline(clone(clf), k_neighbors=k_nb, **kw)
                r = light_eval(pipe, X_train_all[cols], y_train, X_test_all[cols], y_test)
                n_sel = len(lc.trace_selection(pipe, cols)[0])
                rows.append({'analysis': 'preproc ablation', 'variant': vname, 'Scenario': sc,
                             'Model': name, 'n_selected': n_sel, **r})
                print(f'  [{vname} | {sc}] {name}: {n_sel} đặc trưng, macro-F1 {r["Test macro-F1"]:.4f}')
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default=lc.DEFAULT_DATA_DIR)
    ap.add_argument('--out', default='reports/ablation')
    ap.add_argument('--scenarios', nargs='*', default=['A', 'B', 'C'])
    ap.add_argument('--models', nargs='*', default=None)
    ap.add_argument('--skip-tabnet', action='store_true')
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--sensitivity', action='store_true')
    args, _ = ap.parse_known_args(argv)
    os.makedirs(args.out, exist_ok=True)

    merged, biopro_cols, _ = lc.load_merged(args.data_dir)
    ds = lc.build_dataset(merged, biopro_cols, use_biopro=False)
    split = lc.split_data(ds)
    X_train_all, X_test_all, y_train, y_test = split
    print(f'Train {len(y_train)} | Test {len(y_test)} | đặc trưng đầy đủ: {ds.X_all.shape[1]}')

    res, preds, (y_te, boot_idx) = run_scenarios(
        ds, split, args.scenarios, args.models, args.skip_tabnet, args.n_boot, args.out)
    res.to_csv(f'{args.out}/results_ablation_long.csv', index=False)
    print('\n=== TỔNG KẾT (dài) ===')
    print(res[['Scenario', 'Model', 'CV macro-F1', 'CV QWK', 'Test accuracy', 'Test macro-F1',
               'Test QWK', 'within_1_class', 'AUC OvR', 'Brier']].round(4).to_string(index=False))

    abc = [s for s in ('A', 'B', 'C') if s in args.scenarios]
    wide = wide_table(res, abc)
    wide.round(4).to_csv(f'{args.out}/results_table_wide.csv')
    print('\n=== BẢNG RỘNG (như bảng báo cáo) ===')
    print(wide.round(4).to_string())

    # [MỚI] McNemar + Holm giữa các mô hình, riêng từng kịch bản B và C
    import itertools
    y_te_arr = np.asarray(y_te)
    for sc in [s for s in ('B', 'C') if s in args.scenarios]:
        names = [m for (s, m) in preds if s == sc]
        mc_rows = []
        for a, b in itertools.combinations(names, 2):
            n01, n10, p = lc.mcnemar_exact(y_te_arr, preds[(sc, a)], preds[(sc, b)])
            mc_rows.append({'A': a, 'B': b, 'A đúng B sai': n01, 'A sai B đúng': n10, 'p': p})
        if mc_rows:
            mc = pd.DataFrame(mc_rows)
            mc['p_Holm'] = lc.holm_adjust(mc['p'])          # Holm hiệu chỉnh trong từng kịch bản
            mc['có ý nghĩa (p_Holm<0.05)?'] = mc['p_Holm'] < 0.05
            mc.to_csv(f'{args.out}/mcnemar_holm_{sc}.csv', index=False)
            lc.show_table(mc, f'=== McNemar + Holm - Kịch bản {sc} ===', gradient_cols=['p_Holm'])

    # [MỚI] lưu dự đoán test để lần sau kiểm định lại không cần chạy lại cả cell
    pd.DataFrame({f'{s}|{m}': p for (s, m), p in preds.items()}).assign(y_true=y_te_arr) \
      .to_csv(f'{args.out}/test_predictions_all.csv', index=False)

    if args.sensitivity:
        k_nb = lc.smote_k(y_train)
        fast = ['Random Forest', 'XGBoost']
        sens_sc = [s for s in ('A', 'C') if s in args.scenarios] or args.scenarios[:1]
        print('\n##### ĐỘ NHẠY #####')
        models_fast = lc.make_models(include=fast, skip_tabnet=True)
        parts = {
            'merge_classes': sens_merge_classes(X_train_all, X_test_all, y_train, y_test, sens_sc, models_fast, k_nb),
            'imbalance': sens_imbalance(X_train_all, X_test_all, y_train, y_test, sens_sc, k_nb, fast),
            'regression_threshold': sens_regression_threshold(
                X_train_all, X_test_all, y_train, y_test, ds.df_clean.loc[X_train_all.index, 'LBDLDL'], sens_sc),
            'biopro': sens_biopro(merged, biopro_cols, sens_sc, fast),
            'preproc_ablation': sens_preproc_ablation(X_train_all, X_test_all, y_train, y_test, sens_sc, k_nb,
                                                      ['Random Forest']),
        }
        for k, df in parts.items():
            df.to_csv(f'{args.out}/sensitivity_{k}.csv', index=False)
            lc.show_table(df, f"=== Độ nhạy: {k} ===")
        print(f'\nĐã lưu sensitivity_*.csv vào {args.out}/')
    print(f'\nĐã lưu kết quả và ma trận nhầm lẫn vào {args.out}/')


if __name__ == '__main__':
    main(['--sensitivity'])
