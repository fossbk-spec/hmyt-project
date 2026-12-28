"""Run: python 16_feature_selection.py path/to/hf_model_dataset_final.csv.gz
Only aggregate results are written, in the current working directory."""
import os
os.environ['OMP_NUM_THREADS']='2'
import pandas as pd, numpy as np, xgboost as xgb, sys, sklearn
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix
print(xgb.__version__,sklearn.__version__,pd.__version__,np.__version__)
df=pd.read_csv(sys.argv[1],compression='gzip')
assert df.groupby('subject_id').cv_fold.nunique().max()==1
cols=df.drop(columns='subject_id hadm_id admittime dischtime readmit_30d cv_fold egfr_last sbp_last dbp_last bmi_last weight_kg_last'.split()).columns.tolist()
cat='gender admission_type insurance race marital_status admission_location discharge_location'.split()
st=['days_since_last_discharge']
num=[c for c in cols if c not in cat+st]
t=df[df.cv_fold.isin([2,3,4])]
v=df[df.cv_fold==1]
rho=t[num+st].corr(method='spearman')
pairs=sorted([(a,b,rho.loc[a,b]) for i,a in enumerate(rho) for b in rho.columns[i+1:]], key=lambda x:-abs(x[2]))
pd.DataFrame(pairs,columns=['feature1','feature2','rho_train']).to_csv('correlation.csv',index=False)
def train(keep,seed=42):
    n,s,c=([a for a in g if a in keep] for g in [num,st,cat])
    pre=ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),n),
      ('struct',make_pipeline(SimpleImputer(strategy='constant',fill_value=0),StandardScaler()),s),
      ('cat',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore')),c)])
    X=pre.fit_transform(t[keep])
    m=xgb.XGBClassifier(n_estimators=400,learning_rate=.03,max_depth=3,min_child_weight=8,subsample=.9,colsample_bytree=.7,reg_alpha=.01,reg_lambda=.5,scale_pos_weight=1.5,objective='binary:logistic',eval_metric='logloss',tree_method='hist',random_state=seed,n_jobs=2)
    m.fit(X,t.readmit_30d)
    return m,pre,X
def score(model,data,keep,label,split):
    m,pre,X=model
    y=data.readmit_30d.values
    p=m.predict_proba(pre.transform(data[keep]))[:,1]
    tn,fp,fn,tp=confusion_matrix(y,p>=.30).ravel()
    return dict(model=label,split=split,n=len(keep),encoded=X.shape[1],AP=average_precision_score(y,p),ROC_AUC=roc_auc_score(y,p),F1=2*tp/(2*tp+fp+fn),recall=tp/(tp+fn),precision=tp/(tp+fp),specificity=tn/(tn+fp),NB_030=(tp-fp*3/7)/len(y),Brier=np.mean((p-y)**2),TP=tp,FP=fp,FN=fn,TN=tn)
full=train(cols)
base=score(full,v,cols,'full','Validation')
print(base,flush=True)
m,pre,X=full
# Sum signed SHAP across one-hot levels per admission before averaging magnitudes.
vals=m.get_booster().predict(xgb.DMatrix(X),pred_contribs=True)[:,:-1]
names=num+st+[a for a,levels in zip(cat,pre.named_transformers_['cat'][-1].categories_) for _ in levels]
assert len(names)==X.shape[1]==111
imp={a:abs(vals[:,np.array(names)==a].sum(axis=1)).mean() for a in cols}
order=sorted(cols,key=imp.get,reverse=True)
pd.Series(imp).sort_values(ascending=False).rename("mean_abs_SHAP").rename_axis("feature").to_csv("shap_train.csv")
rows=[]
for a in order:
    keep=[z for z in cols if z!=a]
    r=score(train(keep),v,keep,'drop_'+a,'Validation')
    rows.append(dict(feature=a,mean_abs_SHAP_train=imp[a],delta_AP=r['AP']-base['AP'],delta_NB=r['NB_030']-base['NB_030'],**r))
    print(a,round(rows[-1]['delta_AP'],6),flush=True)
pd.DataFrame(rows).to_csv('feature_checks.csv',index=False)
candidates={'top'+str(k):order[:k] for k in [10,15,20,25,30,35]}
candidates['drop_drug_flags']=[a for a in cols if a not in 'beta_blocker acei_arb_arni mra loop_diuretic sglt2_inhibitor'.split()]
candidates['keep_if_removal_hurts_AP']=[r['feature'] for r in rows if r['delta_AP']<0]
candidates['rho_080']=[]
for a in order:
    if all(a not in rho or b not in rho or abs(rho.loc[a,b])<.8 for b in candidates['rho_080']): candidates['rho_080'].append(a)
metrics=[base]
best=-1
for label,subset in candidates.items():
    keep=[a for a in cols if a in subset]
    if not 0<len(keep)<41: continue
    fit=train(keep)
    r=score(fit,v,keep,label,'Validation')
    metrics.append(r)
    if r['AP']>best: best=r['AP']; chosen=(fit,keep,label)
fit,keep,label=chosen
pd.DataFrame({'feature':order,'keep':[int(a in keep) for a in order]}).to_csv('selected.csv',index=False)
# Existing Test used for exploratory comparison only, after fixing selection.
test=df[df.cv_fold==0]
metrics.extend([score(full,test,cols,'full','Test'),score(fit,test,keep,label,'Test')])
pd.DataFrame(metrics).to_csv('comparison.csv',index=False)
print(pd.DataFrame(metrics).round(5).to_string(index=False))
# Check stability of the locked subset on Validation, without changing the selection.
stability=[]
for seed in [42,123,2026]:
    for tag,variables in [('full',cols),(label,keep)]:
        scored=score(train(variables,seed),v,variables,tag,'Validation')
        stability.append(dict(seed=seed,**scored))
pd.DataFrame(stability).to_csv('stability.csv',index=False)
summary=pd.DataFrame(rows).merge(pd.read_csv('selected.csv'),on='feature')
summary.to_csv('feature_checks.csv',index=False)
