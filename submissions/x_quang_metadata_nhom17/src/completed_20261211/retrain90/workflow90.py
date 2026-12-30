"""Patient-separated fresh training + ML support + explicit 90/90 feasibility."""
from pathlib import Path
import json,hashlib,zipfile,sys
import numpy as np,pandas as pd,joblib
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from fusion_protocol import TARGET,KEYS,make_protocol,validate_partition,fit_metadata,sha256,write_json,split_summary,environment_receipt
from objective90 import operating_point,metrics
from training90 import predict

# Canonical UTF-8/LF digest of the SAME recorded V4 patient-role mapping.
# The old Windows-native CSV used CRLF (43a6ae48...), which differs on Colab.
ROLE_DIGEST='1e9ec1209af40c8e3582f1eb3a3cdfa36a24fa64b0c1fcce2f34da9f5b13c425'
METADATA_DIGEST='656af761d7d21924d3a52e18e8fcd58fc98e3dea6b290f90ea11a87097b97184'
DEVELOPMENT={'fusion_fit','calibration','threshold','branch_val'}
ARMS={
 'dense_full':dict(architecture='densenet121',seed=42,loss='sqrt_balanced',epochs=12,patience=3,warmup_epochs=1,batch_size=16,workers=2,backbone_lr=3e-5,head_lr=3e-4),
 'eff_full':dict(architecture='efficientnet_b0',seed=43,loss='unweighted',epochs=12,patience=3,warmup_epochs=1,batch_size=32,workers=2,backbone_lr=3e-5,head_lr=3e-4)}

def patient_role_digest(frame):
    serial=frame[[*KEYS,'role']].sort_values(KEYS).to_csv(index=False,lineterminator='\n')
    return hashlib.sha256(serial.encode('utf-8')).hexdigest()

def discover_dataset(project,cache):
    project=Path(project);cache=Path(cache)
    def find(root):
        if root.exists():
            for p in root.rglob('metadata.csv'):
                if (p.parent/'images').is_dir():return p.parent
    existing=find(cache) or find(project)
    if existing:return existing
    for path in sorted(project.glob('*.zip')):
        with zipfile.ZipFile(path) as z:
            if not any(Path(s).name=='metadata.csv' for s in z.namelist()):continue
            for info in z.infolist():
                dest=(cache/info.filename).resolve()
                if '\\' in info.filename or not dest.is_relative_to(cache.resolve()) or info.external_attr>>16&0o170000==0o120000:raise ValueError('Unsafe ZIP entry')
            cache.mkdir(parents=True,exist_ok=True);z.extractall(cache)
        root=find(cache)
        if root:return root
    raise FileNotFoundError('Put the SAME official CheXchoNet ZIP in PROJECT, or set DATA_ROOT to the extracted metadata.csv + images/ folder. No new dataset is needed.')

def initialise(data_root,run,*,resume=False):
    root=Path(data_root);run=Path(run)
    if sha256(root/'metadata.csv')!=METADATA_DIGEST:raise ValueError('Dataset metadata differs from the recorded old dataset; review before training')
    frame=make_protocol(pd.read_csv(root/'metadata.csv',dtype={'patient_id':str,'cxr_filename':str}),seed=42)
    digest=patient_role_digest(frame)
    if digest!=ROLE_DIGEST:raise ValueError('Patient roles differ from the frozen old protocol')
    missing=[name for name in frame.cxr_filename if not (root/'images'/name).is_file()]
    if missing:raise FileNotFoundError(f'{len(missing)} images missing; check extraction')
    source={p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')}
    plan=dict(target_recall=.9,target_specificity=.9,target_interpretation='<=10% FNR AND <=10% FPR; not accuracy',
        role_digest=digest,metadata_sha256=METADATA_DIGEST,arms=ARMS,source_sha256=source,
        initialisation='Fresh task heads; ImageNet backbone; NO old CheXchoNet weights',
        branch_checkpoint='Maximum specificity at recall>=90% on branch_val; AP tie-break',
        fusion='age/sex metadata ML trained on train; grouped3-fold CV on fusion_fit selects expert or C=.01,.1,1 logistic fusion by maximum minimum(recall,specificity)',
        calibration='separate calibration patients, unweighted sigmoid',
        threshold='separate threshold patients; minimise maximum(FNR,FPR), report target_met false if unattainable',
        historical='previously viewed; no fitting; optional final frozen comparison only',
        independent_validation=False,labels_changed=False,environment=environment_receipt())
    plan_file=run/'public/frozen_training_plan.json'
    if run.exists():
        if not resume or not plan_file.exists() or json.loads(plan_file.read_text())!=plan:raise ValueError('Run exists or source/runtime changed; choose a new RUN_ID or exact resume')
    else:
        for name in ['private','public','models']: (run/name).mkdir(parents=True,exist_ok=True)
        write_json(plan_file,plan);frame.to_csv(run/'private/protocol_manifest.csv',index=False)
        write_json(run/'public/split_summary.json',split_summary(frame))
    return frame

SCORE_COLUMNS=[f'{arm}_{task}' for arm in ARMS for task in ['probability','slvh_probability','dlv_probability']]

def feature_matrix(frame):
    p=frame[SCORE_COLUMNS+['ml_probability']].to_numpy(float)
    if not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all():raise ValueError('Invalid expert scores')
    return np.column_stack([logit(np.clip(p,1e-6,1-1e-6)),frame.age_scaled,frame.sex_binary])

def collect_development(models,manifest,images,run):
    run=Path(run);part=manifest[manifest.role.isin(DEVELOPMENT)].copy()
    ml_path=run/'models/metadata.joblib'
    if ml_path.exists():ml=joblib.load(ml_path)
    else:
        with threadpool_limits(limits=2):ml=fit_metadata(manifest,seed=42,feature_set='age_sex')
        joblib.dump(ml,ml_path);write_json(run/'public/metadata_selection.json',ml['comparisons'])
    part['ml_probability']=ml['model'].predict_proba(part[ml['features']])[:,1]
    for arm,model in models.items():
        cache=run/f'private/{arm}_development_scores.csv';receipt=run/f'public/{arm}_prediction_receipt.json'
        checkpoint=run/arm/'models/best.pt'
        if cache.exists():
            saved=json.loads(receipt.read_text())
            if saved['checkpoint_sha256']!=sha256(checkpoint) or saved['predictions_sha256']!=sha256(cache):raise ValueError('Prediction cache differs from checkpoint/receipt')
            scores=pd.read_csv(cache,dtype={'patient_id':str},float_precision='round_trip')
        else:
            scores=predict(model,part,images,ARMS[arm]);scores.to_csv(cache,index=False)
            write_json(receipt,dict(checkpoint_sha256=sha256(checkpoint),predictions_sha256=sha256(cache)))
        scores=scores.rename(columns={c:f'{arm}_{c}' for c in ['probability','slvh_probability','dlv_probability']})
        part=part.merge(scores,on=KEYS,how='outer',suffixes=('','_score'),validate='one_to_one',indicator=True)
        if not part['_merge'].eq('both').all() or not part[TARGET].eq(part.target).all():raise ValueError('Score/metadata keys or labels mismatch')
        part=part.drop(columns=['_merge','target'])
    return part

def validate_development(frame):
    if set(frame.role)!=DEVELOPMENT or frame.duplicated(KEYS).any() or frame[KEYS].isna().any().any() or frame.groupby('patient_id').role.nunique().max()!=1:raise ValueError('Complete, disjoint development roles required; no historical rows')
    for _,part in frame.groupby('role'):
        if part[TARGET].nunique()!=2:raise ValueError('Each role needs both classes')
    feature_matrix(frame)

def choose_fusion(frame):
    validate_development(frame);fit=frame[frame.role.eq('fusion_fit')].reset_index(drop=True)
    x=feature_matrix(fit);y=fit[TARGET].to_numpy();groups=fit.patient_id
    candidates={f'fusion_C{c}':np.full(len(fit),np.nan) for c in [.01,.1,1.]}
    folds=[]
    for k,(tr,va) in enumerate(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42).split(x,y,groups)):
        if set(groups.iloc[tr])&set(groups.iloc[va]):raise ValueError('CV patient overlap')
        if len(np.unique(y[tr]))!=2 or len(np.unique(y[va]))!=2:raise ValueError('Single-class CV fold')
        folds.append(dict(fold=k,train_patients=int(groups.iloc[tr].nunique()),validation_patients=int(groups.iloc[va].nunique()),overlap=0))
        for c in [.01,.1,1.]:
            model=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=2000,random_state=42))
            with threadpool_limits(limits=2):model.fit(x[tr],y[tr])
            candidates[f'fusion_C{c}'][va]=model.predict_proba(x[va])[:,1]
    for arm in ARMS:candidates[arm]=fit[f'{arm}_probability'].to_numpy()
    candidates['metadata']=fit.ml_probability.to_numpy()
    rows=[]
    for name,p in candidates.items():rows.append(dict(model=name,**operating_point(y,p)))
    winner=max(rows,key=lambda r:(-r['worst_class_error'],r['average_precision'],r['roc_auc']))['model']
    model=None
    if winner.startswith('fusion_C'):
        c=float(winner.split('fusion_C')[1]);model=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=2000,random_state=42))
        with threadpool_limits(limits=2):model.fit(x,y)
    return dict(selected=winner,fusion=model),dict(selected=winner,folds=folds,candidates=rows,scope='OOF fusion selection on reused development; not an independent performance estimate')

def raw_score(bundle,part):
    if bundle['fusion'] is not None:return bundle['fusion'].predict_proba(feature_matrix(part))[:,1]
    return part.ml_probability.to_numpy() if bundle['selected']=='metadata' else part[bundle['selected']+'_probability'].to_numpy()

def fit_final(frame,run):
    validate_development(frame);run=Path(run);bundle_path=run/'models/final_bundle.joblib'
    digest=hashlib.sha256(frame.sort_values(KEYS).to_csv(index=False,lineterminator='\n').encode('utf-8')).hexdigest()
    if bundle_path.exists():
        bundle=joblib.load(bundle_path)
        if bundle['development_digest']!=digest:raise ValueError('Final bundle belongs to different development scores')
        return bundle
    bundle,selection=choose_fusion(frame);write_json(run/'public/fusion_group_cv.json',selection)
    cal=frame[frame.role.eq('calibration')];tuning=frame[frame.role.eq('threshold')]
    calibrator=LogisticRegression(C=1e6,max_iter=2000,random_state=42)
    with threadpool_limits(limits=2):calibrator.fit(logit(np.clip(raw_score(bundle,cal),1e-6,1-1e-6)).reshape(-1,1),cal[TARGET])
    if calibrator.coef_[0,0]<=0:raise RuntimeError('Calibration reverses ranking; inspect model, do not auto-flip predictions')
    bundle['calibrator']=calibrator;bundle['development_digest']=digest
    score=calibrated(bundle,tuning);balanced=operating_point(tuning[TARGET],score);recall90=operating_point(tuning[TARGET],score,mode='recall90')
    bundle['threshold']=balanced['threshold'];bundle['recall90_threshold']=recall90['threshold'];joblib.dump(bundle,bundle_path)
    write_json(run/'public/dual90_threshold_decision.json',dict(selected=bundle['selected'],balanced_point=balanced,recall90_point=recall90,
        target_met=balanced['target_met'],scope='Threshold selection data; not independent test evidence',
        conclusion='Reached both empirical development targets' if balanced['target_met'] else 'NOT reached: no threshold on selected model satisfies both90% targets',
        not_a_clinical_guarantee=True))
    private=frame[KEYS+['role',TARGET]].copy();private['probability']=calibrated(bundle,frame);private.to_csv(run/'private/final_development_scores.csv',index=False)
    report=[]
    for role,part in frame.groupby('role'):
        if role=='fusion_fit':continue
        report.append(dict(role=role,patients=int(part.patient_id.nunique()),**metrics(part[TARGET],calibrated(bundle,part),bundle['threshold'])))
    pd.DataFrame(report).to_csv(run/'public/development_metrics.csv',index=False)
    return bundle

def calibrated(bundle,frame):
    raw=raw_score(bundle,frame);return bundle['calibrator'].predict_proba(logit(np.clip(raw,1e-6,1-1e-6)).reshape(-1,1))[:,1]

def historical_comparison(models,manifest,images,run,bundle):
    run=Path(run);out=run/'public/historical_comparison.json'
    if out.exists():return json.loads(out.read_text())
    part=manifest[manifest.role.eq('historical_test')].copy();ml=joblib.load(run/'models/metadata.joblib')
    part['ml_probability']=ml['model'].predict_proba(part[ml['features']])[:,1]
    for arm,model in models.items():
        scores=predict(model,part,images,ARMS[arm]).rename(columns={c:f'{arm}_{c}' for c in ['probability','slvh_probability','dlv_probability']})
        part=part.merge(scores,on=KEYS,validate='one_to_one')
        if not part[TARGET].eq(part.target).all():raise ValueError('Historical pairing mismatch')
        part=part.drop(columns='target')
    p=calibrated(bundle,part);report=dict(scope='Previously viewed historical comparison; no retuning after this report',
        patients=int(part.patient_id.nunique()),**metrics(part[TARGET],p,bundle['threshold']))
    # CI clusters repeated examinations by patient; frozen threshold, no selection in bootstrap.
    codes,patients=pd.factorize(part.patient_id,sort=True);y=part[TARGET].to_numpy();z=p>=bundle['threshold']
    counts=np.zeros((len(patients),4),int);np.add.at(counts,codes,np.column_stack([(y==0)&~z,(y==0)&z,(y==1)&~z,(y==1)&z]).astype(int))
    rng=np.random.default_rng(42);values=[]
    for _ in range(1000):
        tn,fp,fn,tp=counts[rng.integers(len(patients),size=len(patients))].sum(0)
        if tp+fn and tn+fp:values.append([tp/(tp+fn),tn/(tn+fp)])
    report['conditional_patient_bootstrap_ci95']={name:np.quantile(np.asarray(values)[:,i],[.025,.975]).tolist() for i,name in enumerate(['recall','specificity'])}
    part[KEYS+[TARGET]].assign(probability=p).to_csv(run/'private/historical_predictions.csv',index=False);write_json(out,report);return report

def export_public(run):
    run=Path(run);archive=run/'N17-CheXchoNet-Retrain90-Public.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in run.rglob('*'):
            rel=p.relative_to(run)
            if p.is_file() and 'public' in rel.parts:z.write(p,str(rel))
    return archive
