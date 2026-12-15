"""Replay REFUGE metrics and fit a matched class-prior baseline, no image access.

Preserve the original project OOF CSV order. Optional --vcdr accepts the team's
authorized per-image CSV and returns a separate matched logistic comparator.
Outputs contain aggregate data only.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from sklearn.model_selection import StratifiedKFold

PUBLISHED_THRESHOLD=0.0427973084151744
KEYS=['sensitivity','specificity','precision','f1','accuracy']
def rate(n,d): return float(n/d) if d else None
def results(y,p,cut):
    h=np.asarray(p)>=cut
    tp=int(np.sum(h & (y==1)));fp=int(np.sum(h & (y==0)))
    tn=int(np.sum(~h & (y==0)));fn=int(np.sum(~h & (y==1)))
    return dict(sensitivity=rate(tp,tp+fn),specificity=rate(tn,tn+fp),
        precision=rate(tp,tp+fp),f1=rate(2*tp,2*tp+fp+fn),accuracy=rate(tp+tn,len(y)),
        counts=dict(TP=tp,FN=fn,FP=fp,TN=tn))

def evaluate(path,vcdr=None,nrep=10_000):
    df=pd.read_csv(path)
    assert {'ImgName','split','Label','oof_prob'} <= set(df)
    assert len(df)==800 and not df.ImgName.duplicated().any(), 'Expected ordered archived 800-image OOF file'
    assert set(df['split'])=={'train','val'} and set(df['Label'])=={0,1}
    y=df.Label.to_numpy(int)
    p=df.oof_prob.to_numpy(float)
    assert np.isfinite(p).all() and np.all((p>=0)&(p<=1)) and y.sum()==80
    s=2*y+(df['split'].to_numpy()=='val')
    assert np.bincount(s).tolist()==[360,360,40,40]
    X=np.zeros((len(y),1))
    z=np.empty(len(y)); foldid=np.empty(len(y),int);fresult=[]
    fpr,tpr,cuts=roc_curve(y,p)
    cut=float(cuts[np.argmax(tpr-fpr)])
    assert abs(cut-PUBLISHED_THRESHOLD)<1e-14, 'Different score/cutoff lineage from the report'
    f=list(StratifiedKFold(5,shuffle=True,random_state=42).split(X,s))
    for k,(tr,va) in enumerate(f):
        z[va]=DummyClassifier(strategy='prior').fit(X[tr],y[tr]).predict_proba(X[va])[:,1]
        foldid[va]=k
        fresult.append(dict(fold=k+1,auc=float(roc_auc_score(y[va],p[va])),**results(y[va],p[va],cut)))
    assert np.allclose(z,.10)
    assert np.allclose([v['auc'] for v in fresult],[.8793402778,.9830729167,.9947916667,.8975694444,.9296875],atol=1e-8)
    summary={k:{'mean':float(np.mean([x[k] for x in fresult])),
        'sample_sd':float(np.std([x[k] for x in fresult],ddof=1))} for k in ['auc']+KEYS}
    rng=np.random.RandomState(42); groups=[np.flatnonzero((foldid==fold)&(y==lab)) for fold in range(5) for lab in [0,1]]
    draws=[]
    for _ in range(nrep):
        idx=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])
        draws.append([results(y[idx],p[idx],cut)[k] for k in KEYS])
    ci={k:np.percentile(np.array(draws,dtype=float)[:,i],[2.5,97.5]).tolist() for i,k in enumerate(KEYS)}
    rr={'n':len(y),'positives':int(y.sum()),'threshold':cut,
        'hybrid':dict(auc=float(roc_auc_score(y,p)),average_precision=float(average_precision_score(y,p)),
                      **results(y,p,cut),folds=fresult,mean_sample_sd=summary,fixed_cutoff_ci=ci),
        'class_prior':dict(auc=float(roc_auc_score(y,z)),average_precision=float(average_precision_score(y,z)),
                            **results(y,z,.5)),
        'camera_auc':{'Zeiss':float(roc_auc_score(y[s%2==0],p[s%2==0])),
                      'Canon':float(roc_auc_score(y[s%2==1],p[s%2==1]))},
        'limitations':'Bootstrap conditional on fixed OOF scores and cutoff. Patient grouping unverified; no independent test metrics.'}
    if vcdr:
        c=pd.read_csv(vcdr)
        def norm(col): return ''.join(ch for ch in col.lower() if ch.isalnum())
        cm={norm(k):k for k in c.columns}
        key=next((cm[k] for k in ('imgname','imageid','filename','imagename') if k in cm),None)
        val=next((cm[k] for k in ('vcdr','verticalcdr') if k in cm),None)
        if key is None or val is None: raise ValueError('vCDR CSV needs image filename and vCDR fields')
        mm=c[[key,val]].rename(columns={key:'ImgName',val:'vCDR'})
        mm.ImgName=mm.ImgName.astype(str).map(lambda x:Path(x).name)
        a=df[['ImgName']].merge(mm,on='ImgName',how='left',validate='one_to_one').vCDR.to_numpy(float).reshape(-1,1)
        if not np.isfinite(a).all() or np.any((a<0)|(a>1)): raise ValueError('Valid vCDR required for same 800 distinct images')
        pred=np.empty(len(y))
        for tr,va in f: pred[va]=LogisticRegression().fit(a[tr],y[tr]).predict_proba(a[va])[:,1]
        rr['vcdr_logistic_reference_mask']=dict(auc=float(roc_auc_score(y,pred)),
            average_precision=float(average_precision_score(y,pred)),**results(y,pred,.5))
    return rr

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('oof_csv');ap.add_argument('--vcdr');ap.add_argument('--out');ap.add_argument('--bootstrap',type=int,default=10_000)
    args=ap.parse_args()
    rr=evaluate(args.oof_csv,args.vcdr,args.bootstrap)
    data=json.dumps(rr,indent=2,allow_nan=False)
    if args.out:Path(args.out).write_text(data+'\n',encoding='utf-8')
    else:print(data)
