"""Run with python check_stew.py path/to/02_features_all_epochs.csv"""
import sys,hashlib,platform
from pathlib import Path
import numpy as np,pandas as pd,sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.metrics import roc_auc_score, average_precision_score,confusion_matrix,precision_recall_curve,auc
root=Path(__file__).resolve().parent
source=Path(sys.argv[1])
sha=hashlib.sha256(source.read_bytes()).hexdigest()
assert sha=='8eaeecc5674a4997f8c56f268b7a12c215d48e8bc22a86b46816570ce24b5314'
print(sha,platform.python_version(),np.__version__,pd.__version__,sklearn.__version__)
d=pd.read_csv(source)
y=d.label.to_numpy();g=d.subject.to_numpy()
ids,ix=np.unique(g,return_inverse=True)
assert (len(ids),len(y),sum(y))==(48,6198,2993)
base=[c for c in d if c.startswith(('abs_','rel_'))]
assert len(base)==84
from sklearn.model_selection import PredefinedSplit
folds=[[15,29,32,35,40,44],[2,11,21,28,33,46],[1,9,10,18,25,43],[14,16,17,31,36,41],[6,19,24,30,34,38],[20,22,23,26,45,47],[3,4,13,27,37,39],[5,7,8,12,42,48]]
mapping={i:k for k,fold in enumerate(folds) for i in fold}
assert set(mapping)==set(ids)
test_fold=np.array([mapping[i] for i in g])
def predict(cols,cv):
    x=d[cols].to_numpy();p=np.full(len(y),np.nan)
    for tr,te in cv.split(x,y,g):
        assert set(g[tr]).isdisjoint(g[te])
        assert np.isnan(p[te]).all()
        m=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=3000))
        p[te]=m.fit(x[tr],y[tr]).predict_proba(x[te])[:,1]
    assert np.isfinite(p).all()
    return p
# Same draws across all models. AUC = fraction of positive-negative pairs correctly ranked.
W=np.random.default_rng(42).multinomial(len(ids),np.ones(len(ids))/len(ids),size=2000)
def auc_draws(p):
    scores=[np.sort(p[(ix==i)&(y==0)]) for i in range(len(ids))]
    pos=[p[(ix==i)&(y==1)] for i in range(len(ids))]
    count=np.array([[sum(np.searchsorted(a,b,'left')+np.searchsorted(a,b,'right'))/2 for a in scores] for b in pos])
    assert np.isclose(count.sum()/(sum(y)*sum(1-y)),roc_auc_score(y,p))
    return ((W@count)*W).sum(1)/((W@np.array(list(map(len,pos))))*(W@np.array(list(map(len,scores)))))
def measures(z,p):
    tn,fp,fn,tp=confusion_matrix(z,p>=.5,labels=[0,1]).ravel()
    pr,rc,_=precision_recall_curve(z,p)
    return dict(auc=roc_auc_score(z,p),recall=tp/(tp+fn),specificity=tn/(tn+fp),f1_high=2*tp/(2*tp+fp+fn),ba=(tp/(tp+fn)+tn/(tn+fp))/2,pr_auc_trapz=auc(rc,pr),average_precision=average_precision_score(z,p),tn=tn,fp=fp,fn=fn,tp=tp)
sets={'full':base,'regional':[c for c in d if c.startswith('reg_')],'ratios':base+[c for c in d if c.startswith('ratio_')],'theta_only':[c for c in base if '_theta_' in c],'no_art_channels':[c for c in base if not c.endswith(('_T7','_T8','_AF3','_AF4','_F7','_F8'))]}
for b in ['theta','alpha','beta']:sets['no_'+b]=[c for c in base if '_'+b+'_' not in c]
for b in ['abs','rel']:sets[b]=[c for c in base if c.startswith(b+'_')]
rows=[];subject=[];summary=[]
for key,cols in sets.items():
    p=predict(cols,PredefinedSplit(test_fold));a=roc_auc_score(y,p);draws=auc_draws(p)
    if key=='full':ref=draws;full=a;oof=p
    lo,hi=np.quantile(draws-ref,[.025,.975])
    rows.append([key,len(cols),a,a-full,lo,hi])
for label,p in [('GroupKFold8',oof),('LOSO',predict(base,LeaveOneGroupOut()))]:
    summary.append(dict(method=label,**measures(y,p)))
    for i in ids:subject.append(dict(method=label,subject=i,**measures(y[g==i],p[g==i])))
for name,frame in [('paired_delta',pd.DataFrame(rows,columns=['model','n','auc','delta','lo95','hi95'])),('scores',pd.DataFrame(summary)),('subjects',pd.DataFrame(subject))]:
    frame.to_csv(root/(name+'.csv'),index=False)
    if name!='subjects':print(frame.to_string(index=False))
    else:print(frame.groupby('method').auc.describe())

pd.DataFrame({"subject":ids,"test_fold":[mapping[i] for i in ids]}).to_csv(root/"folds.csv",index=False)
ci=[]
for method in ["GroupKFold8","LOSO"]:
    df=pd.DataFrame(subject).query("method==@method")
    tn,fp,fn,tp=(W@df[["tn","fp","fn","tp"]].values).T
    probs=oof if method=="GroupKFold8" else p
    order=np.argsort(-probs)
    # Trapezoidal PR integral for each subject cluster resample, with tied scores combined.
    ends=np.r_[np.flatnonzero(np.diff(probs[order])),len(order)-1]
    pr=[]
    for w in W:
        weights=w[ix[order]]
        tp0=np.cumsum(weights*y[order])[ends];tot=np.cumsum(weights)[ends]
        use=np.diff(tot,prepend=0)>0
        pr.append(np.trapezoid(np.r_[1,tp0[use]/tot[use]],np.r_[0,tp0[use]/tp0[-1]]))
    for name,v in dict(auc=auc_draws(probs),recall=tp/(tp+fn),specificity=tn/(tn+fp),f1_high=2*tp/(2*tp+fp+fn),ba=(tp/(tp+fn)+tn/(tn+fp))/2,pr_auc_trapz=pr).items():
        ci.append([method,name,next(row[name] for row in summary if row["method"]==method),*np.quantile(v,[.025,.975])])
pd.DataFrame(ci,columns=['method','metric','estimate','lo95','hi95']).to_csv(root/'ci.csv',index=False)
