"""Dataset/source checks, two Colab training arms and private score caching."""
from pathlib import Path
import json,zipfile,shutil
import numpy as np,pandas as pd,torch
from fusion_protocol import TARGET,KEYS,sha256,write_json,split_summary,environment_receipt
from workflow90 import discover_dataset,METADATA_DIGEST,DEVELOPMENT
from source_locator import locate,dataset_location
from repair_audit import load_completed
from research_training import CONFIG,ARMS,WEIGHT_SHA,train,predict
from research_fusion import paired_frame,evaluate

OFFICIAL_ZIP='chexchonet-a-chest-radiograph-dataset-with-gold-standard-echocardiography-labels-1.0.0.zip'

def checked_extract(archive,target):
    target=Path(target);target.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        if not any(Path(i.filename).name=='metadata.csv' for i in z.infolist()):raise ValueError('Not the official image dataset ZIP')
        for info in z.infolist():
            dest=(target/info.filename).resolve()
            if '\\' in info.filename or not dest.is_relative_to(target.resolve()) or info.external_attr>>16&0o170000==0o120000:raise ValueError('Unsafe ZIP entry')
        z.extractall(target)

def resolve_dataset(project,override=''):
    cache=Path('/content/chexchonet_retrain90_cache')
    # Existing local extraction is reused across notebook reruns.
    if cache.exists():
        for p in cache.rglob('metadata.csv'):
            if (p.parent/'images').is_dir() and sha256(p)==METADATA_DIGEST:
                names=pd.read_csv(p,usecols=['cxr_filename'],dtype=str).cxr_filename
                if all((p.parent/'images'/name).is_file() for name in names):return p.parent
                print('Incomplete Colab image cache found; repairing from the original source...',flush=True)
    chosen=dataset_location(project,override)
    if chosen.is_file():
        checked_extract(chosen,cache);data=discover_dataset(cache,cache)
    elif (chosen/'metadata.csv').exists() and (chosen/'images').is_dir():data=chosen
    else:
        archives=list(chosen.rglob(OFFICIAL_ZIP))
        if len(archives)>1:raise ValueError('Multiple official ZIPs visible; set DATASET_PATH explicitly')
        if len(archives)==1:
            print('Extracting the existing official ZIP into Colab temporary disk...',flush=True)
            checked_extract(archives[0],cache);data=discover_dataset(cache,cache)
        else:data=discover_dataset(chosen,cache)
    if sha256(data/'metadata.csv')!=METADATA_DIGEST:raise ValueError('Dataset metadata checksum differs')
    if str(data).startswith('/content/drive/'):
        # Train images on the VM disk, avoiding repeated mounted-Drive reads.
        local=cache/'mounted_dataset_copy';local.mkdir(parents=True,exist_ok=True)
        print('Copying existing extracted images to Colab VM disk once...',flush=True)
        shutil.copytree(data/'images',local/'images',dirs_exist_ok=True);shutil.copy2(data/'metadata.csv',local/'metadata.csv');data=local
    return data

def prepare(project,out,source_path='',dataset_path=''):
    project=Path(project);out=Path(out);source=locate(project,source_path)
    required=['private/final_development_scores.csv','public/dual90_threshold_decision.json']
    for arm in ['dense_full','eff_full']:
        required += [f'private/{arm}_development_scores.csv',f'public/{arm}_prediction_receipt.json',f'{arm}/public/best_checkpoint.json']
    missing=[name for name in required if not (source/name).is_file()]
    if missing:raise FileNotFoundError('Shared source folder is incomplete: '+', '.join(missing))
    for folder in ['models','private','public']:(out/folder).mkdir(parents=True,exist_ok=True)
    source_files={p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')}
    plan=dict(config=CONFIG,arms=ARMS,source_sha256=source_files,metadata_sha256=METADATA_DIGEST,
        pretraining_sha256=WEIGHT_SHA,source_manifest_sha256=sha256(source/'private/protocol_manifest.csv'),
        old_final_scores_sha256=sha256(source/'private/final_development_scores.csv'),
        model_training_role='train',checkpoint_selection_role='branch_val',fusion_selection_role='fusion_fit grouped OOF',
        calibration_role='calibration',threshold_role='threshold',goal='FNR<.20 AND FPR<.20 on all 2212 images',
        original_labels_changed=False,observed_echo_used_as_predictor=False,historical_used=False,
        independent_validation=False,compute_location='Google Colab only')
    path=out/'public/frozen_experiment_plan.json'
    if path.exists() and json.loads(path.read_text())!=plan:raise ValueError('Source or settings changed. Preserve this run and choose a new EXPERIMENT_ID.')
    write_json(path,plan)
    data=resolve_dataset(project,dataset_path)
    manifest,old,old_bundle=load_completed(source,data,out)
    if len(manifest[manifest.role.eq('train')])!=50233:raise ValueError('Training cohort changed')
    missing=[name for name in manifest.cxr_filename if not (data/'images'/name).is_file()]
    if missing:raise FileNotFoundError(str(len(missing))+' source images missing; no examples have been dropped')
    manifest.to_csv(out/'private/protocol_manifest.csv',index=False)
    write_json(out/'public/split_summary.json',split_summary(manifest))
    write_json(out/'public/runtime.json',environment_receipt())
    print('Source:',source,'\nDataset:',data,'\nOutput:',out,flush=True)
    return manifest,old,old_bundle,data

def run_experiment(manifest,old,old_bundle,data,out):
    if not torch.cuda.is_available():raise RuntimeError('Select a Colab GPU runtime')
    out=Path(out);development=manifest[manifest.role.isin(DEVELOPMENT)].copy();new={}
    for arm in ARMS:
        arm_dir=out/arm
        for folder in ['public','private','models']:(arm_dir/folder).mkdir(parents=True,exist_ok=True)
        score_path=arm_dir/'private/development_predictions.csv';receipt_path=arm_dir/'public/prediction_receipt.json'
        if score_path.exists() and receipt_path.exists():
            receipt=json.loads(receipt_path.read_text())
            if sha256(score_path)!=receipt['predictions_sha256'] or sha256(arm_dir/'models/best.pt')!=receipt['checkpoint_sha256']:raise ValueError('Saved image predictions/checkpoint changed')
            scores=pd.read_csv(score_path,dtype={'patient_id':str},float_precision='round_trip')
            print(arm,': verified cached predictions; skip training and inference.',flush=True)
        else:
            model,aux=train(manifest,data/'images',arm_dir,arm,out/'pretrained_cache')
            scores=predict(model,development,data/'images',aux,CONFIG);scores.to_csv(score_path,index=False)
            write_json(receipt_path,dict(predictions_sha256=sha256(score_path),checkpoint_sha256=sha256(arm_dir/'models/best.pt'),rows=len(scores),historical_used=False))
            del model;torch.cuda.empty_cache()
        new[arm]=scores
    paired=paired_frame(old,new)
    paired.to_csv(out/'private/paired_development_predictions.csv',index=False)
    result=evaluate(paired,old_bundle,out)
    print(json.dumps(result,indent=2),flush=True);return result

def export_public(out):
    out=Path(out);archive=out/'N17-CheXchoNet-CheXpert-Multitask-Public.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        # Explicit directory allowlist: never sweep all run files into a ZIP.
        for prefix in ['public','chex_direct/public','chex_auxiliary/public']:
            for path in (out/prefix).glob('*'):
                if path.is_file():z.write(path,path.relative_to(out).as_posix())
    return archive
