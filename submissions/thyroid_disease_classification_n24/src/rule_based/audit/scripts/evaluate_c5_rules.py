import os
import json
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix, classification_report
from parse_allhypo import get_allhypo_datasets

def load_rules_spec():
    with open('rule_based/audit/sources/c5_rules_spec.json', 'r', encoding='utf-8') as f:
        return json.load(f)

# Ánh xạ nhãn Allhypo sang nhãn 3 lớp của C5.0
LABEL_MAP = {
    'primary hypothyroid': 'primary',
    'compensated hypothyroid': 'compensated',
    'negative': 'negative',
    'secondary hypothyroid': 'out_of_scope'
}

def evaluate_condition(val, op, thresh):
    if pd.isna(val):
        return False
    if op == '==':
        return str(val).strip().lower() == str(thresh).strip().lower()
    elif op == '>':
        return float(val) > float(thresh)
    elif op == '<=':
        return float(val) <= float(thresh)
    elif op == '<':
        return float(val) < float(thresh)
    elif op == '>=':
        return float(val) >= float(thresh)
    return False

def check_rule_match(row, rule, use_calculated_fti=False):
    for cond in rule['conditions']:
        attr = cond['attribute']
        # Ánh xạ tên thuộc tính sang cột DataFrame
        col_name = attr.replace(' ', '_')
        val = row.get(col_name)
        if attr == 'FTI' and use_calculated_fti:
            tt4 = row.get('TT4')
            t4u = row.get('T4U')
            if pd.notna(tt4) and pd.notna(t4u) and t4u > 0:
                val = tt4 / t4u
            else:
                val = np.nan
        if not evaluate_condition(val, cond['operator'], cond['value']):
            return False
    return True

def predict_single_row(row, rules, default_class='negative', use_calculated_fti=False):
    triggered_rules = []
    votes = {}
    
    for rule in rules:
        if check_rule_match(row, rule, use_calculated_fti=use_calculated_fti):
            triggered_rules.append(rule)
            cls = rule['target_class']
            conf = rule['confidence']
            votes[cls] = votes.get(cls, 0.0) + conf
            
    if not votes:
        return {
            'predicted_class': default_class,
            'is_default': True,
            'triggered_rule_ids': [],
            'has_conflict': False,
            'total_votes': {}
        }
        
    # Lớp có tổng vote lớn nhất
    sorted_votes = sorted(votes.items(), key=lambda x: x[1], reverse=True)
    winner_class = sorted_votes[0][0]
    has_conflict = len(votes) > 1
    
    return {
        'predicted_class': winner_class,
        'is_default': False,
        'triggered_rule_ids': [r['rule_id'] for r in triggered_rules],
        'has_conflict': has_conflict,
        'total_votes': votes
    }

def run_evaluation():
    print("--- ĐÁNH GIÁ 9 QUY TẮC C5.0 TRÊN DATASET ALLHYPO ---")
    spec = load_rules_spec()
    rules = spec['rules']
    default_class = spec['ruleset_metadata']['default_class']
    
    df_train, df_test = get_allhypo_datasets()
    
    datasets = {
        'allhypo_train': df_train,
        'allhypo_test': df_test,
        'allhypo_full': pd.concat([df_train, df_test], ignore_index=True)
    }
    
    # 1. Đánh giá từng quy tắc đơn lẻ (Individual Rule Metrics)
    rule_metrics = []
    for dname, df in datasets.items():
        # Chỉ xét các ca trong phạm vi 3 lớp
        df_eval = df[df['diagnosis'].isin(['primary hypothyroid', 'compensated hypothyroid', 'negative'])].copy()
        df_eval['c5_target'] = df_eval['diagnosis'].map(LABEL_MAP)
        
        for rule in rules:
            rid = rule['rule_id']
            rclass = rule['target_class']
            stated_conf = rule['confidence']
            
            # Đánh giá với FTI ghi sẵn
            matches = df_eval.apply(lambda r: check_rule_match(r, rule, use_calculated_fti=False), axis=1)
            cov_count = matches.sum()
            tp = ((matches) & (df_eval['c5_target'] == rclass)).sum()
            fp = ((matches) & (df_eval['c5_target'] != rclass)).sum()
            prec = tp / cov_count if cov_count > 0 else 0.0
            
            rule_metrics.append({
                'dataset': dname,
                'rule_id': rid,
                'target_class': rclass,
                'stated_confidence': stated_conf,
                'coverage_count': cov_count,
                'coverage_pct': round(cov_count / len(df_eval) * 100, 2),
                'true_positives': tp,
                'false_positives': fp,
                'empirical_precision': round(prec, 4),
                'confidence_diff': round(prec - stated_conf, 4)
            })
            
    df_rule_metrics = pd.DataFrame(rule_metrics)
    os.makedirs('rule_based/audit/processed', exist_ok=True)
    df_rule_metrics.to_csv('rule_based/audit/processed/individual_rule_metrics.csv', index=False, encoding='utf-8-sig')
    print("Exported individual_rule_metrics.csv")
    
    # 2. Đánh giá toàn bộ bộ quy tắc (Ruleset Metrics)
    ruleset_summary = []
    
    for dname, df in datasets.items():
        for fti_mode in [False, True]:
            mode_str = "calculated_FTI" if fti_mode else "recorded_FTI"
            
            # Lọc bỏ secondary hypothyroid (2 ca) để đánh giá chuẩn 3 lớp
            df_eval = df[df['diagnosis'].isin(['primary hypothyroid', 'compensated hypothyroid', 'negative'])].copy()
            df_eval['c5_target'] = df_eval['diagnosis'].map(LABEL_MAP)
            
            preds = df_eval.apply(lambda r: predict_single_row(r, rules, default_class, use_calculated_fti=fti_mode), axis=1)
            
            y_true = df_eval['c5_target'].tolist()
            y_pred = [p['predicted_class'] for p in preds]
            is_def = [p['is_default'] for p in preds]
            has_conf = [p['has_conflict'] for p in preds]
            
            acc = accuracy_score(y_true, y_pred)
            macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
            bal_acc = balanced_accuracy_score(y_true, y_pred)
            default_rate = sum(is_def) / len(df_eval)
            conflict_rate = sum(has_conf) / len(df_eval)
            rule_coverage = 1.0 - default_rate
            
            # Precision/Recall từng lớp
            rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
            
            ruleset_summary.append({
                'dataset': dname,
                'fti_mode': mode_str,
                'total_samples': len(df_eval),
                'accuracy': round(acc, 4),
                'balanced_accuracy': round(bal_acc, 4),
                'macro_f1': round(macro_f1, 4),
                'rule_coverage': round(rule_coverage, 4),
                'default_class_rate': round(default_rate, 4),
                'conflict_rate': round(conflict_rate, 4),
                'precision_negative': round(rep['negative']['precision'], 4),
                'recall_negative': round(rep['negative']['recall'], 4),
                'f1_negative': round(rep['negative']['f1-score'], 4),
                'precision_primary': round(rep['primary']['precision'], 4),
                'recall_primary': round(rep['primary']['recall'], 4),
                'f1_primary': round(rep['primary']['f1-score'], 4),
                'precision_compensated': round(rep['compensated']['precision'], 4),
                'recall_compensated': round(rep['compensated']['recall'], 4),
                'f1_compensated': round(rep['compensated']['f1-score'], 4)
            })
            
    df_ruleset = pd.DataFrame(ruleset_summary)
    df_ruleset.to_csv('rule_based/audit/processed/ruleset_metrics.csv', index=False, encoding='utf-8-sig')
    print("Exported ruleset_metrics.csv")
    
    # In báo cáo tóm tắt trên tập Test
    print("\n--- TÓM TẮT HIỆU NĂNG BỘ QUY TẮC TRÊN ALLHYPO TEST (972 SAMPLES) ---")
    test_rows = df_ruleset[df_ruleset['dataset'] == 'allhypo_test']
    for _, r in test_rows.iterrows():
        print(f"Chế độ: {r['fti_mode']} | Accuracy: {r['accuracy']*100:.2f}% | Balanced Acc: {r['balanced_accuracy']*100:.2f}% | Macro F1: {r['macro_f1']*100:.2f}%")
        print(f"  Negative     : Prec = {r['precision_negative']:.4f}, Recall = {r['recall_negative']:.4f}, F1 = {r['f1_negative']:.4f}")
        print(f"  Primary      : Prec = {r['precision_primary']:.4f}, Recall = {r['recall_primary']:.4f}, F1 = {r['f1_primary']:.4f}")
        print(f"  Compensated  : Prec = {r['precision_compensated']:.4f}, Recall = {r['recall_compensated']:.4f}, F1 = {r['f1_compensated']:.4f}")
        print(f"  Rule Coverage: {r['rule_coverage']*100:.2f}% | Default Rate: {r['default_class_rate']*100:.2f}% | Conflict Rate: {r['conflict_rate']*100:.2f}%\n")

if __name__ == '__main__':
    run_evaluation()
