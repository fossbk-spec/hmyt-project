"""Create a traceable index of selected aggregate tables, never patient rows."""
from pathlib import Path
import csv, hashlib, json, io, math

ROOT = Path(__file__).resolve().parents[1]
TABLES = {
    'main_test': ['xgboost_final_test_results','xgboost_final_test_metrics_95ci',
                  'xgboost_final_test_ci_calibration_summary','xgboost_final_test_dca_summary',
                  'xgboost_final_test_fairness_by_group','xgboost_final_test_fairness_gaps',
                  'xgboost_error_analysis_counts','xgboost_shap_global_importance'],
    'validation': [m+'_validation_threshold_analysis' for m in
                   ['logistic','random_forest','xgboost','lightgbm','xgboost_tuned','logistic_tuned']],
    'ablation_original':['ablation_results_full'],
    'ablation_rerun':['ablation_rerun'],
    'rerun09':['final_test_script09_rerun'],
    'selection':['comparison','stability'],
    'sample_size':['formal_sample_size_summary','formal_sample_size_sensitivity']
}

def value(x):
    if not x or x.strip().lower() in {'nan','na'}: return None
    try: n=float(x)
    except ValueError: return x
    if not math.isfinite(n): raise ValueError(x)
    return int(x) if x.isdigit() else n

def build(root):
    out={}
    for group, tables in TABLES.items():
        out[group]={}
        for name in tables:
            p=root/'report'/(name+'.csv')
            raw=p.read_bytes().replace(b'\r\n',b'\n')
            reader=csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
            if not reader.fieldnames or any(k.lower() in {'hadm_id','subject_id','patient_id','stay_id','admittime','dischtime'} for k in reader.fieldnames):
                raise ValueError(p)
            rows=[]
            for row in reader:
                if None in row or len(rows)>=500: raise ValueError(p)
                rows.append(dict(csv_line=reader.line_num,values={k:value(v) for k,v in row.items()}))
            if not rows: raise ValueError(p)
            out[group][name]=dict(source=p.relative_to(root).as_posix(),sha256_lf=hashlib.sha256(raw).hexdigest(),rows=rows)
    main=out['main_test']
    x=main['xgboost_final_test_results']['rows'][0]['values']
    for r in main['xgboost_final_test_metrics_95ci']['rows']:
        v=r['values']
        if v['metric'] in x and not math.isclose(x[v['metric']],v['estimate'],abs_tol=1e-7):
            raise ValueError('Conflicting estimates: '+v['metric'])
    if x['tn']+x['tp']+x['fp']+x['fn']!=x['n_test_admissions']: raise ValueError('Invalid counts')
    target=root/'results'/'results.json'
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(target, sum(len(g) for g in out.values()), 'tables')
if __name__=='__main__': build(ROOT)
