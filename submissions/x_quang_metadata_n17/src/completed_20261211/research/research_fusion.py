"""Group-OOF comparison to ORIGINAL fusion, then separate calibration/threshold."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd,joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from scipy.special import logit
from fusion_protocol import KEYS,TARGET,sha256,write_json
from objective90 import metrics,operating_point
from workflow90 import SCORE_COLUMNS,feature_matrix,DEVELOPMENT

NEW=[f'{arm}_{task}' for arm in ['chex_direct','chex_auxiliary'] for task in ['probability','slvh_probability','dlv_probability']]

def metrics20(y,p,cut):
    r=metrics(y,p,cut);r['target_met']=bool(5*r['fn']<r['fn']+r['tp'] and 5*r['fp']<r['fp']+r['tn']);return r

def paired_frame(old,new):
    frame=old.copy()
    for arm,score in new.items():
        if score.duplicated(KEYS).any():raise ValueError('Duplicate image prediction')
        renamed=score.rename(columns={c:arm+'_'+c for c in ['probability','slvh_probability','dlv_probability']})
        frame=frame.merge(renamed,on=KEYS,how='outer',validate='one_to_one',indicator=True)
        if not frame['_merge'].eq('both').all() or not frame[TARGET].eq(frame.target).all():raise ValueError('Incomplete or mismatched expert pairing')
        frame=frame.drop(columns=['target','_merge'])
    if set(frame.role)!=DEVELOPMENT or frame.groupby('patient_id').role.nunique().max()!=1:raise ValueError('Wrong development patient roles')
    p=frame[NEW+SCORE_COLUMNS+['ml_probability']].to_numpy(float)
    if not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all():raise ValueError('Invalid model probabilities')
    return frame

def matrix(frame):
    # No observed echo measurements or identifiers can enter inference inputs.
    p=frame[SCORE_COLUMNS+NEW+['ml_probability']].to_numpy(float)
    return np.column_stack([logit(np.clip(p,1e-6,1-1e-6)),frame[['age_scaled','sex_binary']].to_numpy(float)])

def make_lr(c,seed):return make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=2000,random_state=seed))

def select(frame,old_bundle,seed=42,repeats=300):
    fit=frame[frame.role.eq('fusion_fit')].reset_index(drop=True);y=fit[TARGET].to_numpy(int);groups=fit.patient_id
    folds=list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=seed).split(np.zeros(len(y)),y,groups))
    for tr,va in folds:
        if set(groups.iloc[tr])&set(groups.iloc[va]):raise ValueError('Patient overlap in fusion folds')
        if len(np.unique(y[tr]))!=2 or len(np.unique(y[va]))!=2:raise ValueError('Single-class fold')
    old_name=old_bundle['selected'];base=np.full(len(y),np.nan)
    if old_name.startswith('fusion_C'):
        c=float(old_name.removeprefix('fusion_C'));old_x=feature_matrix(fit)
        for tr,va in folds:
            model=make_lr(c,seed)
            with threadpool_limits(limits=2):model.fit(old_x[tr],y[tr]);base[va]=model.predict_proba(old_x[va])[:,1]
    else:
        column='ml_probability' if old_name=='metadata' else old_name+'_probability'
        base=fit[column].to_numpy(float)
    scores={'original_fusion_oof':base};configs={}
    for arm in ['chex_direct','chex_auxiliary']:
        name=arm+'_image_only';scores[name]=fit[arm+'_probability'].to_numpy(float);configs[name]=dict(expert=arm+'_probability')
    scores['new_image_average']=.5*(fit.chex_direct_probability.to_numpy()+fit.chex_auxiliary_probability.to_numpy())
    configs['new_image_average']=dict(average=True)
    x=matrix(fit)
    for c in [.01,.1]:
        name=f'new_fusion_C{c}';p=np.full(len(y),np.nan)
        for tr,va in folds:
            model=make_lr(c,seed)
            with threadpool_limits(limits=2):model.fit(x[tr],y[tr]);p[va]=model.predict_proba(x[va])[:,1]
        scores[name]=p;configs[name]=dict(C=c)
    rows=[]
    for name,p in scores.items():
        point=operating_point(y,p);rows.append(dict(model=name,utility=1-point['worst_class_error'],**metrics20(y,p,point['threshold'])))
    candidates=[r for r in rows if r['model']!='original_fusion_oof'];winner=max(candidates,key=lambda r:(r['utility'],r['average_precision']))
    baseline=next(r for r in rows if r['model']=='original_fusion_oof');gain=winner['utility']-baseline['utility']
    codes,patients=pd.factorize(groups,sort=True);rng=np.random.default_rng(seed);deltas=[]
    from repair_fusion import balanced_utility
    for _ in range(repeats):
        w=np.bincount(rng.integers(len(patients),size=len(patients)),minlength=len(patients))[codes]
        if np.sum(w*y) and np.sum(w*(1-y)):
            deltas.append(balanced_utility(y,scores[winner['model']],w)-balanced_utility(y,base,w))
    if len(deltas)<.8*repeats:raise ValueError('Insufficient valid bootstrap replicates')
    ci=np.quantile(deltas,[.025,.975]).tolist();accepted=bool(gain>=.01 and ci[0]>0)
    config=configs[winner['model']];model=None
    if 'C' in config:
        model=make_lr(config['C'],seed)
        with threadpool_limits(limits=2):model.fit(x,y)
    receipt=dict(winner=winner['model'],original_model=old_name,candidates=rows,utility_gain=gain,
        conditional_patient_bootstrap_gain_ci95=ci,accepted_by_internal_gate=accepted,minimum_gain=.01,
        selected_before_threshold=winner['model'] if accepted else 'original_locked',
        threshold_or_calibration_labels_used_for_selection=False,historical_used=False,
        caveat='Conditional reused-development comparison, not independent validation or an unconditional significance test')
    return dict(name=winner['model'],config=config,model=model),receipt

def raw(bundle,frame):
    cfg=bundle['config']
    if 'expert' in cfg:return frame[cfg['expert']].to_numpy(float)
    if cfg.get('average'):return .5*(frame.chex_direct_probability.to_numpy()+frame.chex_auxiliary_probability.to_numpy())
    return bundle['model'].predict_proba(matrix(frame))[:,1]

def evaluate(frame,old_bundle,out,repeats=300):
    out=Path(out);path=out/'public/research_decision.json'
    digest=hashlib.sha256(frame.sort_values(KEYS).to_csv(index=False,lineterminator='\n').encode()).hexdigest()
    if path.exists():
        result=json.loads(path.read_text())
        if result['development_digest']!=digest:raise ValueError('Saved result belongs to different predictions')
        return result
    bundle,selection=select(frame,old_bundle,repeats=repeats);write_json(out/'public/group_cv_selection.json',selection)
    pd.DataFrame(selection['candidates']).to_csv(out/'public/fusion_fit_comparison.csv',index=False)
    cal=frame[frame.role.eq('calibration')];tune=frame[frame.role.eq('threshold')]
    if len(tune)!=2212 or int(tune[TARGET].sum())!=285 or tune.patient_id.nunique()!=741:raise ValueError('Threshold cohort changed')
    calibrator=LogisticRegression(C=1e6,max_iter=2000,random_state=42)
    with threadpool_limits(limits=2):calibrator.fit(logit(np.clip(raw(bundle,cal),1e-6,1-1e-6)).reshape(-1,1),cal[TARGET])
    before=metrics20(tune[TARGET],tune.original_probability,old_bundle['threshold'])
    if calibrator.coef_[0,0]<=0:
        result=dict(development_digest=digest,selected_before_threshold='original_locked',reason='Candidate calibration slope is nonpositive; no automatic sign flip',target_met=before['target_met'],original=before,independent_validation=False)
        write_json(path,result);return result
    probability=calibrator.predict_proba(logit(np.clip(raw(bundle,tune),1e-6,1-1e-6)).reshape(-1,1))[:,1]
    point=operating_point(tune[TARGET],probability);after=metrics20(tune[TARGET],probability,point['threshold'])
    accepted=selection['accepted_by_internal_gate']
    result=dict(development_digest=digest,selected_before_threshold=selection['selected_before_threshold'],
        candidate=bundle['name'],candidate_target_met=after['target_met'],target_met=after['target_met'] if accepted else before['target_met'],
        original=before,candidate_threshold_result=after,delta_fn=after['fn']-before['fn'],delta_fp=after['fp']-before['fp'],
        original_files_preserved=True,historical_used=False,independent_validation=False,
        evaluation_scope='All 2212 reused development threshold images; counts are per image, not per patient',
        model_selection_scope='fusion_fit OOF only; calibration then threshold selection on disjoint patient roles',
        threshold_labels_used_to_change_selected_model=False)
    bundle.update(calibrator=calibrator,threshold=point['threshold'],development_digest=digest)
    joblib.dump(bundle,out/'models/research_candidate_bundle.joblib')
    tune[KEYS+[TARGET]].assign(candidate_probability=probability,original_probability=tune.original_probability).to_csv(out/'private/paired_threshold_predictions.csv',index=False)
    pd.DataFrame([dict(model='original_locked',**before),dict(model=bundle['name'],**after)]).to_csv(out/'public/threshold_comparison.csv',index=False)
    write_json(path,result);return result
