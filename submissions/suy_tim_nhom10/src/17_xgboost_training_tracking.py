"""Additional monitoring run, locked model of script 09, no Test scoring."""
import argparse, hashlib, json, time, platform, subprocess
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import version
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score,log_loss
from tensorboard.summary.writer.event_file_writer import EventFileWriter
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary

PARAMS=dict(n_estimators=400, learning_rate=.03, max_depth=3, min_child_weight=8,
            subsample=.9,colsample_bytree=.7,reg_alpha=.01,reg_lambda=.5,scale_pos_weight=1.5,
            objective='binary:logistic',eval_metric='logloss',tree_method='hist',random_state=42,n_jobs=-1)
CAT='gender admission_type insurance race marital_status admission_location discharge_location'.split()
STRUCT=['days_since_last_discharge']
DROP='subject_id hadm_id admittime dischtime readmit_30d cv_fold egfr_last sbp_last dbp_last bmi_last weight_kg_last'.split()

def run(df,out,params,expected=True):
    if df.subject_id.isna().any() or not df.cv_fold.isin(range(5)).all() or df.groupby('subject_id').cv_fold.nunique().max()!=1:
        raise ValueError('Invalid folds or patient overlap')
    train=df[df.cv_fold.isin([2,3,4])]
    val=df[df.cv_fold==1]
    cols=[c for c in df if c not in DROP]
    if expected and (len(train),len(val),len(cols),train.readmit_30d.sum(),val.readmit_30d.sum())!=(42045,14010,41,10517,3503):
        raise ValueError('Unexpected cohort/feature count. Check dataset version before running.')
    numeric=[c for c in cols if c not in CAT+STRUCT]
    prep=ColumnTransformer([
        ('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),numeric),
        ('struct',make_pipeline(SimpleImputer(strategy='constant',fill_value=0),StandardScaler()),STRUCT),
        ('cat',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore')),CAT)])
    a=prep.fit_transform(train[cols])
    b=prep.transform(val[cols])
    if expected and a.shape[1]!=111: raise ValueError('Expected 111 encoded features')
    sets={'train':(a,train.readmit_30d),'validation':(b,val.readmit_30d)}
    model=xgb.XGBClassifier(**params)
    model.fit(a,train.readmit_30d,eval_set=list(sets.values()),verbose=False)
    hist=model.evals_result()
    rows=[]
    out.mkdir(parents=True,exist_ok=False)
    writer=EventFileWriter(str(out/'tensorboard'))
    try:
        for i in range(1,params['n_estimators']+1):
            row={'round':i}
            for j,(label,(X,y)) in enumerate(sets.items()):
                prob=model.predict_proba(X,iteration_range=(0,i))[:,1]
                loss=hist[f'validation_{j}']['logloss'][i-1]
                if i==params['n_estimators'] and not np.isclose(loss,log_loss(y,prob),atol=1e-5):
                    raise ValueError('Log loss mismatch')
                row[label+'_logloss']=loss
                row[label+'_ap']=average_precision_score(y,prob)
            rows.append(row)
            writer.add_event(Event(wall_time=time.time(),step=i,summary=Summary(value=[
                Summary.Value(tag=k,simple_value=float(v)) for k,v in row.items() if k!='round'])))
            if i%50==0:
                writer.flush()
                print(i,row,flush=True)
    finally: writer.close()
    score=pd.DataFrame(rows)
    score.to_csv(out/'xgboost_training_history.csv',index=False)
    for metric,title,file in [('logloss','Log loss','01_learning_curve_logloss.png'),('ap','Average Precision','02_learning_curve_ap.png')]:
        fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
        for key,name,color in [('train','Train','#005288'),('validation','Validation','#bd4200')]:
            series=score[key+'_'+metric]
            ax.plot(score['round'],series,color=color,lw=2,label=f'{name} ({series.iloc[-1]:.4f})')
        ax.set(title='XGBoost · '+title,xlabel='Vòng boosting',ylabel=title)
        ax.grid(alpha=.2)
        ax.legend()
        fig.savefig(out/file,dpi=180)
        plt.close(fig)
    return rows[-1]

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    start=time.perf_counter()
    stamp=datetime.now(timezone.utc)
    out=args.output/stamp.strftime('%Y%m%dT%H%M%SZ')
    with args.data.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    if digest.lower()!='e25f1ca4ab818a97a5b90aff2182e6c118792f7c94101196eebcfb707ceb762a':
        print('WARNING: file checksum differs from the archived gzip. Verify provenance before use.')
    final=run(pd.read_csv(args.data),out,PARAMS)
    try:
        sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=Path(__file__).resolve().parent).strip()
    except (OSError,subprocess.CalledProcessError): sha=None
    meta=dict(start_utc=stamp.isoformat(),seconds=time.perf_counter()-start,git_head=sha,
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              data_sha256=digest,python=platform.python_version(),xgboost=xgb.__version__,
              packages={k:version(k) for k in ['scikit-learn','numpy','pandas','matplotlib','tensorboard']},
              params=PARAMS,train_folds=[2,3,4],validation_fold=1,last_round=final)
    (out/'run.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    print('DONE',out)
