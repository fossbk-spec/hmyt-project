"""Metadata ablations and guarded fusion; threshold/historical rows never select a model."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd,joblib
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_curve
from threadpoolctl import threadpool_limits
from fusion_protocol import KEYS,TARGET,write_json
from objective90 import operating_point,metrics
from workflow90 import DEVELOPMENT

SCORE_FEATURES=['dense_full_probability','dense_full_slvh_probability','dense_full_dlv_probability',
    'eff_full_probability','eff_full_slvh_probability','eff_full_dlv_probability','cxr_probability','cxr_slvh','cxr_dlv']
EXPERTS=['dense_full_probability','eff_full_probability','cxr_probability']

def validate_frame(frame):
    required={*KEYS,'role',TARGET,'age_scaled','sex_binary',*SCORE_FEATURES}
    if not required.issubset(frame.columns) or set(frame.role)!=DEVELOPMENT or frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():raise ValueError('Missing or duplicate development records')
    if frame.groupby('patient_id').role.nunique().max()!=1 or not frame[TARGET].isin([0,1]).all():raise ValueError('Patient leakage or invalid labels')
    for _,part in frame.groupby('role'):
        if part[TARGET].nunique()!=2:raise ValueError('Each development role needs both classes')
    matrix(frame,True)

def matrix(frame,metadata):
    p=frame[SCORE_FEATURES].to_numpy(float)
    if not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all():raise ValueError('Invalid CXR expert probabilities')
    x=logit(np.clip(p,1e-6,1-1e-6))
    if metadata:
        m=frame[['age_scaled','sex_binary']].to_numpy(float)
        if not np.isfinite(m).all() or not ((m>=0)&(m<=1)).all():raise ValueError('Invalid age/sex features')
        x=np.column_stack([x,m])
    return x

def balanced_utility(y,p,weights=None):
    fpr,tpr,t=roc_curve(y,p,sample_weight=weights,drop_intermediate=False)
    return float(np.minimum(tpr,1-fpr).max())

def select_guarded(frame,*,bootstrap=300,seed=42):
    validate_frame(frame);fit=frame[frame.role.eq('fusion_fit')].reset_index(drop=True)
    y=fit[TARGET].to_numpy();groups=fit.patient_id;codes,patients=pd.factorize(groups,sort=True)
    baseline=max(EXPERTS,key=lambda c:balanced_utility(y,fit[c]));baseline_scores=fit[baseline].to_numpy()
    folds=list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=seed).split(np.zeros(len(y)),y,groups))
    oof={};records=[];fold_receipts=[]
    for fold,(tr,va) in enumerate(folds):
        if set(groups.iloc[tr])&set(groups.iloc[va]):raise ValueError('CV patient leakage')
        if len(np.unique(y[tr]))!=2 or len(np.unique(y[va]))!=2:raise ValueError('Both classes required in each fold')
        fold_receipts.append(dict(fold=fold,train_patients=int(groups.iloc[tr].nunique()),validation_patients=int(groups.iloc[va].nunique()),overlap=0))
    for meta in [False,True]:
        x=matrix(fit,meta)
        for c in [.01,.1]:
            name=f'LR_C{c}_metadata{int(meta)}';p=np.full(len(y),np.nan)
            for tr,va in folds:
                model=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=2000,random_state=seed))
                with threadpool_limits(limits=2):model.fit(x[tr],y[tr])
                p[va]=model.predict_proba(x[va])[:,1]
            if not np.isfinite(p).all():raise ValueError('Incomplete OOF coverage')
            oof[name]=p;records.append(dict(name=name,metadata=meta,C=c,utility=balanced_utility(y,p),**operating_point(y,p)))
    winner=max(records,key=lambda r:(r['utility'],r['average_precision']))
    base_utility=balanced_utility(y,baseline_scores);gain=winner['utility']-base_utility
    rng=np.random.default_rng(seed);deltas=[]
    for _ in range(bootstrap):
        w=np.bincount(rng.integers(len(patients),size=len(patients)),minlength=len(patients))[codes]
        if np.sum(w*y) and np.sum(w*(1-y)):
            deltas.append(balanced_utility(y,oof[winner['name']],w)-balanced_utility(y,baseline_scores,w))
    if len(deltas)<.8*bootstrap:raise ValueError('Insufficient bootstrap classes')
    ci=np.quantile(deltas,[.025,.975]).tolist();passed=bool(gain>=.01 and ci[0]>0)
    bundle=dict(selected=winner['name'] if passed else baseline,expert=None if passed else baseline,metadata_used=winner['metadata'] if passed else False,model=None)
    if passed:
        model=make_pipeline(StandardScaler(),LogisticRegression(C=winner['C'],max_iter=2000,random_state=seed))
        with threadpool_limits(limits=2):model.fit(matrix(fit,winner['metadata']),y)
        bundle['model']=model
    receipt=dict(selected=bundle['selected'],metadata_used=bundle['metadata_used'],best_single_expert=baseline,
        single_expert_utility=base_utility,group_cv_candidates=records,best_fusion=winner['name'],fusion_gain=gain,
        conditional_patient_bootstrap_ci95=ci,fusion_accepted=passed,minimum_gain=.01,bootstrap_repeats=len(deltas),folds=fold_receipts,
        scope='Reused development screening; bootstrap conditional on trained CNNs and OOF selection, no independent significance claim',
        historical_used=False,threshold_labels_used_for_model_selection=False)
    return bundle,receipt

def raw_scores(bundle,frame):
    if bundle['model'] is None:return frame[bundle['expert']].to_numpy()
    return bundle['model'].predict_proba(matrix(frame,bundle['metadata_used']))[:,1]

def probability(bundle,frame):
    return bundle['calibrator'].predict_proba(logit(np.clip(raw_scores(bundle,frame),1e-6,1-1e-6)).reshape(-1,1))[:,1]

def compare_final(frame,old_bundle,out,*,bootstrap=1000):
    validate_frame(frame);out=Path(out)
    digest=hashlib.sha256(frame.sort_values(KEYS).to_csv(index=False,lineterminator='\n').encode()).hexdigest()
    saved=out/'models/repair_bundle.joblib'
    if saved.exists():
        bundle=joblib.load(saved)
        if bundle['development_digest']!=digest:raise ValueError('Existing repair belongs to different scores')
        return json.loads((out/'public/repair_decision.json').read_text())
    bundle,selection=select_guarded(frame);write_json(out/'public/guarded_fusion_selection.json',selection)
    cal=frame[frame.role.eq('calibration')];tune=frame[frame.role.eq('threshold')]
    calibrator=LogisticRegression(C=1e6,max_iter=2000,random_state=42)
    with threadpool_limits(limits=2):calibrator.fit(logit(np.clip(raw_scores(bundle,cal),1e-6,1-1e-6)).reshape(-1,1),cal[TARGET])
    if calibrator.coef_[0,0]<=0:
        result=dict(retained='original_run',reason='Nonpositive calibration slope; no post-hoc sign flip or threshold repair',target_met=False)
        write_json(out/'public/repair_decision.json',result);return result
    bundle['calibrator']=calibrator;bundle['development_digest']=digest
    p=probability(bundle,tune);y=tune[TARGET].to_numpy();old=tune.original_probability.to_numpy()
    balanced=operating_point(y,p);recall90=operating_point(y,p,mode='recall90');bundle['threshold']=balanced['threshold'];joblib.dump(bundle,saved)
    before=metrics(y,old,old_bundle['threshold']);before90=operating_point(y,old,mode='recall90')
    comparison=pd.DataFrame([dict(model='old_locked',policy='balanced',**before),dict(model='repair',policy='balanced',**balanced),dict(model='old',policy='recall90',**before90),dict(model='repair',policy='recall90',**recall90)])
    comparison.to_csv(out/'public/old_vs_repair.csv',index=False)
    codes,patients=pd.factorize(tune.patient_id,sort=True);counts=np.zeros((len(patients),8),int)
    blocks=[]
    for values,cut in [(old,old_bundle['threshold']),(p,bundle['threshold'])]:
        positive=values>=cut;blocks.append(np.column_stack([(y==0)&~positive,(y==0)&positive,(y==1)&~positive,(y==1)&positive]).astype(int))
    np.add.at(counts,codes,np.column_stack(blocks));rng=np.random.default_rng(42);differences=[]
    for _ in range(bootstrap):
        a=counts[rng.integers(len(patients),size=len(patients))].sum(0);differences.append([int(a[6]-a[2]),int(a[5]-a[1])])
    result=dict(selected=bundle['selected'],metadata_used=bundle['metadata_used'],target_met=balanced['target_met'],balanced_point=balanced,recall90_point=recall90,
        candidate_only=True,original_run_preserved=True,
        delta_fn_vs_old=balanced['fn']-before['fn'],delta_fp_vs_old=balanced['fp']-before['fp'],
        both_error_counts_lower=bool(balanced['fn']<before['fn'] and balanced['fp']<before['fp']),
        conditional_patient_bootstrap_delta_ci95={k:np.quantile(np.asarray(differences)[:,i],[.025,.975]).tolist() for i,k in enumerate(['fn','fp'])},
        independent_validation=False,historical_used=False,scope='Reused threshold-selection data; no future90/90 guarantee or independent superiority claim')
    write_json(out/'public/repair_decision.json',result)
    cases=frame[KEYS+['role',TARGET,'age','sex','slvh','dlv']].copy();cases['old_probability']=frame.original_probability;cases['repair_probability']=probability(bundle,frame)
    cases.to_csv(out/'private/repair_error_cases.csv',index=False)
    return result
