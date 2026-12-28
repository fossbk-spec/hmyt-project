"""Compare baseline and added GerABS/DDInter features on the same cohort.
Default: exploratory train/validation only. --evaluate-test: fit calibration on
validation and evaluate fixed models on test; use only after locking choices.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

KEY = ['primaryid','caseid']
BASE = ['age_years','sex','n_unique_meds']
G = 'gerabs_reported_entry_sum'
D = 'ddi_reported_entry_pair_count'
RAW = KEY + ['caseversion','fall_reported'] + BASE

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gerabs',default='results/gerabs/05_ML_GHEP_GerABS_2018.csv')
    p.add_argument('--ddi',default='results/ddi/05_ML_GHEP_DDI.csv')
    p.add_argument('--gerabs-meta',default='results/gerabs/07_THONG_KE.json')
    p.add_argument('--ddi-meta',default='results/ddi/07_THONG_KE.json')
    p.add_argument('--split',default='BASELINE_KET_QUA/split_manifest.csv')
    p.add_argument('--out',default='results/mo_hinh_ket_hop')
    p.add_argument('--evaluate-test',action='store_true')
    a=p.parse_args()
    if a.evaluate_test: raise SystemExit("Chi dung validation o buoc nay.")
    gm=json.loads(Path(a.gerabs_meta).read_text(encoding='utf-8-sig'))
    dm=json.loads(Path(a.ddi_meta).read_text(encoding='utf-8-sig'))
    snapshot=gm.get('rxnorm_snapshot_sha256')
    if not snapshot or snapshot!=dm.get('rxnorm_snapshot_sha256'):
        raise ValueError('GerABS va DDInter khong cung snapshot RxNorm.')
    if 'DDInter' not in dm.get('source',''):
        raise ValueError('Can dung DDInter, khong phai DrugBank.')
    dtype={k:'string' for k in KEY+['sex']}
    g=pd.read_csv(a.gerabs,usecols=RAW+[G,'gerabs_status'],dtype=dtype)
    d=pd.read_csv(a.ddi,usecols=RAW+[D,'ddi_status'],dtype=dtype)
    if g[KEY].isna().any().any() or d[KEY].isna().any().any() or g.duplicated(KEY).any() or d.duplicated(KEY).any():
        raise ValueError('ID thieu hoac trung.')
    df=g.merge(d,on=KEY,how='outer',validate='one_to_one',indicator=True,suffixes=('','_ddi'))
    if not df['_merge'].eq('both').all(): raise ValueError('Hai file khong cung danh sach ho so.')
    for c in RAW[2:]:
        x,y=df[c],df[c+'_ddi']
        if not ((x.eq(y)).fillna(False)|(x.isna()&y.isna())).all():
            raise ValueError('Du lieu goc khong khop: '+c)
    df=df[RAW+[G,D,'gerabs_status','ddi_status']].copy()
    for c in ['age_years','n_unique_meds','fall_reported','caseversion',G,D]: df[c]=pd.to_numeric(df[c],errors='coerce')
    df=df[df.fall_reported.isin([0,1])&df.caseid.notna()]
    df=df.sort_values(['caseid','caseversion'],na_position='first').drop_duplicates('caseid',keep='last')
    df=df[df.age_years.isna()|df.age_years.between(65,115)].copy()
    df['sex']=df.sex.fillna('UNKNOWN').str.upper().str.strip().where(lambda x:x.isin(['F','M']),'UNKNOWN')
    split=pd.read_csv(a.split,dtype={k:'string' for k in KEY})
    required=KEY+['split','n_reported_drugs','n_unique_meds_canonical','fall_reported_manifest']
    if not set(required).issubset(split.columns):
        raise ValueError('Manifest thieu cot: '+str(set(required)-set(split.columns)))
    split=split[required].copy()
    if split[KEY].isna().any().any() or split.caseid.duplicated().any() or not split.split.isin(['train','validation','test']).all():
        raise ValueError('Manifest khong hop le.')
    df=split.merge(df,on=KEY,how='left',indicator=True,validate='one_to_one')
    if not df['_merge'].eq('both').all():
        raise ValueError('Ho so trong manifest khong khop hai file dac trung.')
    count=pd.to_numeric(df.n_reported_drugs,errors='coerce')
    label=pd.to_numeric(df.fall_reported_manifest,errors='coerce')
    if not label.eq(df.fall_reported).all() or not label.isin([0,1]).all():
        raise ValueError('Nhan FALL khong khop manifest.')
    if not (np.isfinite(count)&count.ge(1)&count.mod(1).eq(0)).all():
        raise ValueError('So muc thuoc ghi nhan khong hop le.')
    df['n_unique_meds']=count.astype(int)
    df['eligible']=df.age_years.between(65,115)&df.sex.isin(['F','M'])&df[G].notna()&df[D].notna()&df.gerabs_status.eq('FULLY_MAPPED_TO_ACB_SCALE')&df.ddi_status.eq('ALL_COMPONENTS_MATCHED_TO_DOWNLOAD')
    if not df.eligible.all() or not np.isfinite(df[[G,D]].to_numpy(float)).all() or (df[[G,D]]<0).any().any():
        raise ValueError('Manifest co ho so khong dat kiem dinh.')
    print(df.groupby('split').fall_reported.agg(['size','sum','mean']).to_string(),flush=True)
    df=df[df.split.ne('test')].copy()
    cohort=[]
    for s,ds in df.groupby('split'):
        for label,sub in [('all',ds),('included',ds[ds.eligible]),('excluded',ds[~ds.eligible])]:
            cohort.append(dict(split=s,group=label,n=len(sub),fall_n=int(sub.fall_reported.sum()),fall_rate=float(sub.fall_reported.mean()) if len(sub) else None))
    tr=df[df.split.eq('train')&df.eligible]; va=df[df.split.eq('validation')&df.eligible]
    te=df[df.split.eq('test')&df.eligible] if a.evaluate_test else None
    for part in [tr,va]+([te] if a.evaluate_test else []):
        if part.fall_reported.nunique()!=2: raise ValueError('Tap du lieu thieu mot lop.')
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    rows=[]; preds=[]
    def record(name,stage,y,pr):
        rows.append(dict(model=name,stage=stage,n=len(y),fall_n=int(y.sum()),roc_auc=roc_auc_score(y,pr),average_precision=average_precision_score(y,pr),brier_score=brier_score_loss(y,pr),mean_probability=float(np.mean(pr))))
    variants=[
        ('Baseline',['age_years','n_unique_meds'],['sex']),
        ('Baseline + GerABS',['age_years','n_unique_meds',G],['sex']),
        ('Baseline + DDI',['age_years','n_unique_meds',D],['sex']),
        ('Baseline + GerABS + DDI',['age_years','n_unique_meds',G,D],['sex']),
        ('Age + Sex',['age_years'],['sex']),
        ('GerABS + DDI',[G,D],[])]
    for name,nums,cats in variants:
        feat=nums+cats
        transforms=[('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),nums)]
        if cats: transforms.append(('cat',OneHotEncoder(handle_unknown='ignore'),cats))
        pre=ColumnTransformer(transforms)
        model=make_pipeline(pre,LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42))
        model.fit(tr[feat],tr.fall_reported.astype(int))
        vp=model.predict_proba(va[feat])[:,1]; record(name,'validation_raw',va.fall_reported,vp)
        if a.evaluate_test:
            cal=LogisticRegression(C=1e6,max_iter=1000).fit(model.decision_function(va[feat]).reshape(-1,1),va.fall_reported.astype(int))
            raw=model.predict_proba(te[feat])[:,1]; pr=cal.predict_proba(model.decision_function(te[feat]).reshape(-1,1))[:,1]
            record(name,'test_raw',te.fall_reported,raw); record(name,'test_calibrated',te.fall_reported,pr)
            preds.append(pd.DataFrame({'model':name,'caseid':te.caseid.to_numpy(),'y_true':te.fall_reported.to_numpy(),'prob_raw':raw,'prob_calibrated':pr}))
    pd.DataFrame(cohort).to_csv(out/'cohort_coverage.csv',index=False,encoding='utf-8-sig')
    metrics=pd.DataFrame(rows); metrics.to_csv(out/'metrics.csv',index=False,encoding='utf-8-sig')
    if preds: pd.concat(preds,ignore_index=True).to_csv(out/'test_predictions.csv',index=False,encoding='utf-8-sig')
    meta={'snapshot_sha256':snapshot,'input_hashes':{k:sha(getattr(a,k)) for k in ['gerabs','ddi','gerabs_meta','ddi_meta','split']},'test_evaluated':a.evaluate_test,'cohort':cohort,'note':'Medication count uses distinct drug_seq per report, not distinct active ingredients. Complete-case common cohort; missing scores not imputed as zero. DDI counts only documented pairs, not confirmed absence or coadministration. Calibration fitted only on validation for optional test. Test previously inspected for baseline, not external validation. Source selection exploratory; incomplete RxNorm and selection bias limit interpretation.'}
    (out/'metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print(pd.DataFrame(cohort).to_string(index=False)); print(metrics.to_string(index=False)); print('Ket qua:',out.resolve())
if __name__=='__main__': main()
