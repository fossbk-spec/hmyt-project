"""Audit aggregate metrics from saved N12 test predictions; no model fitting."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix

NAMES = ['M3_AUC', 'M3_AP', 'M3_Brier_raw', 'M3_Brier_calibrated', 'M0_AUC', 'M0_AP',
         'M0_Brier_calibrated', 'delta_AUC_M3_minus_M0', 'delta_AP_M3_minus_M0',
         'delta_Brier_cal_M3_minus_M0', 'sensitivity', 'specificity', 'precision', 'f1']

def metrics(y, r, c, b, bc, threshold):
    au, ap = roc_auc_score(y,r), average_precision_score(y,r)
    a0,p0 = roc_auc_score(y,b), average_precision_score(y,b)
    br,b0 = brier_score_loss(y,c),brier_score_loss(y,bc)
    tn,fp,fn,tp = confusion_matrix(y,c>=threshold,labels=[0,1]).ravel()
    def ratio(a,b): return a/b if b else 0.0
    return [au,ap,brier_score_loss(y,r),br,a0,p0,b0,au-a0,ap-p0,br-b0,
            ratio(tp,tp+fn),ratio(tn,tn+fp),ratio(tp,tp+fp),ratio(2*tp,2*tp+fp+fn)]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions',type=Path,required=True,help='Private input, must remain local.')
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--n-bootstrap',type=int,default=1000)
    args=p.parse_args()
    if args.n_bootstrap<1: p.error('n-bootstrap must be positive')
    start=time.monotonic()
    cfg=json.loads(args.config.read_text(encoding='utf-8-sig'))
    d=pd.read_csv(args.predictions,dtype={'caseid':'string','primaryid':'string'})
    if len(d)!=39975 or not d.caseid.notna().all() or not d.caseid.is_unique:
        raise ValueError(f'Wrong Test version: expected 39975 unique reports; got {len(d)} rows.')
    if not d.fall_reported.isin([0,1]).all() or int(d.fall_reported.sum())!=1011:
        raise ValueError('Wrong Test version: expected 1011 FALL labels.')
    y,r,c,b,bc=[d[x].to_numpy() for x in ['fall_reported','M3_raw','M3_calibrated','M0_raw','M0_calibrated']]
    assert np.isfinite(np.column_stack([r,c,b,bc])).all()
    assert ((np.column_stack([r,c,b,bc])>=0)&(np.column_stack([r,c,b,bc])<=1)).all()
    t=float(cfg['threshold'])
    predicted=d.M3_predicted.astype(str).str.lower().map({'true':True,'false':False,'1':True,'0':False})
    if predicted.isna().any() or not np.array_equal(predicted.to_numpy(dtype=bool),c>=t):
        raise ValueError('Prediction threshold mismatch.')
    point=metrics(y,r,c,b,bc,t)
    rng=np.random.default_rng(42); draws=[]
    for i in range(args.n_bootstrap):
        j=rng.integers(0,len(y),len(y))
        if np.unique(y[j]).size==2: draws.append(metrics(y[j],r[j],c[j],b[j],bc[j],t))
    assert len(draws)>=.95*args.n_bootstrap
    ar=np.asarray(draws)
    result=pd.DataFrame({'metric':NAMES,'estimate':point,'ci_low':np.quantile(ar,.025,axis=0),
                        'ci_high':np.quantile(ar,.975,axis=0),'n_bootstrap':len(draws)})
    args.out.mkdir(parents=True,exist_ok=True)
    result.to_csv(args.out/'kiem_tra_metrics.csv',index=False,encoding='utf-8-sig')
    meta={'method':'recalculation from saved private Test scores, not end-to-end training',
          'n':len(d),'fall_n':int(y.sum()),'threshold':t,'seed':42,'n_bootstrap':len(draws),
          'predictions_sha256':hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
          'config_sha256':hashlib.sha256(args.config.read_bytes()).hexdigest(),
          'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,
          'scikit-learn':sklearn.__version__,'platform':platform.platform(),
          'elapsed_seconds':round(time.monotonic()-start,3)}
    (args.out/'kiem_tra_metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(result.to_string(index=False));print(json.dumps(meta,indent=2))
if __name__=='__main__': main()
