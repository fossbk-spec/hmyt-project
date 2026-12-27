"""Colab-only CheXpert fine tuning, controlled direct/auxiliary arms."""
from pathlib import Path
import json,hashlib,time,random,urllib.request
import numpy as np,pandas as pd,torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader
from torchvision.models import densenet121
from torchvision import transforms
from PIL import Image
from tqdm.auto import tqdm
from fusion_protocol import TARGET,KEYS,sha256,write_json
from objective90 import operating_point
from training90 import atomic_save,worker_seed

WEIGHT_NAME='chex-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt'
WEIGHT_URL='https://github.com/mlmed/torchxrayvision/releases/download/v1/'+WEIGHT_NAME
WEIGHT_SHA='1a914ae802170187a4852e594708206c12468eeeefd66aa4e8e26141649d61a4'
CONT=['ivsd','lvpwd','lvidd']
CONFIG=dict(epochs=6,patience=2,warmup_epochs=1,batch_size=24,workers=2,seed=20261212,
    backbone_lr=2e-5,head_lr=2e-4,auxiliary_weight=.2,ranking_weight=.05,weight_decay=1e-4)
ARMS={'chex_direct':False,'chex_auxiliary':True}

def auxiliary_transform(train):
    if not train.role.eq('train').all():raise ValueError('Auxiliary scale must use TRAIN only')
    values=train[CONT].to_numpy(float);valid=np.isfinite(values)&(values>0)
    if (valid.sum(0)<2).any():raise ValueError('Too few valid train auxiliary outcomes')
    clean=np.where(valid,values,np.nan)
    center=np.nanmedian(clean,axis=0);scale=np.nanpercentile(clean,75,axis=0)-np.nanpercentile(clean,25,axis=0)
    return dict(center=center.tolist(),scale=np.maximum(scale,.01).tolist(),
        invalid_auxiliary_values_per_field=(~valid).sum(0).tolist(),fit_role='train',binary_examples_removed=0)

class Records(Dataset):
    def __init__(self,frame,images,aux,training=False):
        self.frame=frame.reset_index(drop=True);self.images=Path(images);self.training=training;self.aux=aux
        self.augment=transforms.RandomAffine(degrees=3,translate=(.02,.02),fill=0) if training else None
    def __len__(self):return len(self.frame)
    def __getitem__(self,i):
        r=self.frame.iloc[i]
        with Image.open(self.images/r.cxr_filename) as im:
            im=im.convert('L')
            if im.size!=(224,224):raise ValueError('Expected native224 source image')
            if self.augment:im=self.augment(im)
            x=torch.from_numpy((np.array(im,dtype=np.float32,copy=True)/255*2048-1024)[None])
        y=torch.tensor([r[TARGET],r.slvh,r.dlv],dtype=torch.float32)
        # Observed echo values are read ONLY by the training dataset.
        values=np.zeros(3,np.float32);mask=np.zeros(3,bool)
        if self.training:
            raw=r[CONT].to_numpy(float);mask=np.isfinite(raw)&(raw>0)
            values=np.where(mask,(raw-np.array(self.aux['center']))/np.array(self.aux['scale']),0).astype(np.float32)
        return x,y,torch.from_numpy(values),torch.from_numpy(mask),np.float32(r.get('patient_weight',1)),str(r.patient_id),str(r.cxr_filename)

def loader(frame,images,aux,cfg,training=False,generator=None):
    return DataLoader(Records(frame,images,aux,training),batch_size=cfg['batch_size'],shuffle=training,
        num_workers=cfg['workers'],pin_memory=True,generator=generator,worker_init_fn=worker_seed,persistent_workers=False)

def build_model(with_aux,cache,pretrained=True):
    model=densenet121(weights=None,drop_rate=.1)
    model.features.conv0=nn.Conv2d(1,64,7,2,3,bias=False)
    model.classifier=nn.Linear(1024,6 if with_aux else 3)
    if pretrained:
        cache=Path(cache);cache.mkdir(parents=True,exist_ok=True);path=cache/WEIGHT_NAME
        if not path.exists():
            temp=path.with_suffix('.download');urllib.request.urlretrieve(WEIGHT_URL,temp)
            if sha256(temp)!=WEIGHT_SHA:raise ValueError('Downloaded CheXpert checkpoint hash differs')
            temp.replace(path)
        if sha256(path)!=WEIGHT_SHA:raise ValueError('CheXpert checkpoint checksum differs')
        # This pinned official release is a serialized XRV module, not a plain
        # state_dict. Verify its exact published artifact hash BEFORE loading.
        import torchxrayvision
        source=torch.load(path,map_location='cpu',weights_only=False)
        if not isinstance(source,nn.Module) or not hasattr(source,'features'):raise ValueError('Unexpected verified CheXpert artifact format')
        features=source.features.state_dict()
        model.features.load_state_dict(features,strict=True)
        del source
    return model

def multitask_loss(output,y,aux,mask,weights,pos_weight,with_aux,cfg):
    if y.ndim!=2 or y.shape[1]!=3 or not torch.equal(y[:,0],torch.maximum(y[:,1],y[:,2])):raise ValueError('Invalid binary target structure')
    if not torch.isfinite(y).all() or not ((y==0)|(y==1)).all():raise ValueError('Invalid binary targets')
    expected=6 if with_aux else 3
    if output.shape!=(len(y),expected):raise ValueError('Wrong task output shape')
    bce=F.binary_cross_entropy_with_logits(output[:,:3].float(),y.float(),pos_weight=pos_weight.float(),reduction='none')
    per_row=bce[:,0]+.25*(bce[:,1]+bce[:,2])
    loss=(per_row*weights).mean()
    if with_aux:
        if not torch.isfinite(aux).all():raise ValueError('Nonfinite transformed auxiliary target')
        regression=F.smooth_l1_loss(output[:,3:].float(),aux.float(),reduction='none')
        valid_count=mask.sum(1);valid_row=valid_count>0
        if valid_row.any():
            per_row=(regression*mask).sum(1)/valid_count.clamp_min(1)
            loss=loss+cfg['auxiliary_weight']*(per_row[valid_row]*weights[valid_row]).mean()
    pos=output[y[:,0]==1,0].float();neg=output[y[:,0]==0,0].float()
    if len(pos) and len(neg):loss=loss+cfg['ranking_weight']*F.softplus(neg[:,None]-pos[None,:]).mean()
    return loss

@torch.inference_mode()
def predict(model,frame,images,aux,cfg):
    if frame.role.eq('historical_test').any():raise ValueError('Historical inference disabled in this experiment')
    model.eval();rows=[]
    for x,y,_,_,_,patients,files in loader(frame,images,aux,cfg):
        with torch.autocast('cuda',dtype=torch.float16):output=model(x.cuda(non_blocking=True))
        p=torch.sigmoid(output[:,:3].float()).cpu().numpy()
        if not np.isfinite(p).all():raise RuntimeError('Nonfinite predictions')
        rows.extend(dict(patient_id=a,cxr_filename=b,target=int(t[0]),probability=float(s[0]),slvh_probability=float(s[1]),dlv_probability=float(s[2])) for a,b,t,s in zip(patients,files,y,p))
    return pd.DataFrame(rows)

def train(manifest,images,run,arm,cache,cfg=None):
    if not torch.cuda.is_available():raise RuntimeError('Train only in a Colab GPU runtime')
    cfg=dict(CONFIG if cfg is None else cfg);with_aux=ARMS[arm];run=Path(run)
    for folder in ['models','public','private']:(run/folder).mkdir(parents=True,exist_ok=True)
    if manifest.groupby('patient_id').role.nunique().max()!=1:raise ValueError('Patient overlap')
    train=manifest[manifest.role.eq('train')].copy();val=manifest[manifest.role.eq('branch_val')]
    if not len(train) or train[TARGET].nunique()!=2 or val[TARGET].nunique()!=2:raise ValueError('Both classes required')
    train['patient_weight']=1/train.groupby('patient_id').patient_id.transform('size');train.patient_weight/=train.patient_weight.mean()
    aux=auxiliary_transform(train);y=train[[TARGET,'slvh','dlv']].to_numpy(float);w=train.patient_weight.to_numpy()
    positives=(w[:,None]*y).sum(0);negatives=(w[:,None]*(1-y)).sum(0)
    if (positives<=0).any() or (negatives<=0).any():raise ValueError('Missing training task class')
    pw=np.sqrt(negatives/positives).clip(1,4)
    receipt=dict(config=cfg,arm=arm,auxiliary=with_aux,torch_version=str(torch.__version__),pretraining_sha256=WEIGHT_SHA,source_sha256=sha256(__file__),
        cohort=hashlib.sha256(manifest[[*KEYS,'role',TARGET,'slvh','dlv']].sort_values(KEYS).to_csv(index=False,lineterminator='\n').encode()).hexdigest(),
        auxiliary_transform=aux,training_images=len(train),selection_images=len(val),
        sampling='all train images each epoch; inverse examination-count patient weights',
        selection='branch_val minimum(recall,specificity), AP tie-break',observed_echo_predictors=False)
    plan=run/'public/training_plan.json'
    if plan.exists() and json.loads(plan.read_text())!=receipt:raise ValueError('Existing run source/config/cohort changed; use a new EXPERIMENT_ID')
    write_json(plan,receipt)
    last=run/'models/last.pt';best=run/'models/best.pt';done=run/'public/training_complete.json'
    state=torch.load(last,map_location='cpu',weights_only=True) if last.exists() else None
    if state and state['receipt']!=receipt:raise ValueError('Cannot resume different training plan')
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed'])
    generator=torch.Generator().manual_seed(cfg['seed']);model=build_model(with_aux,cache,pretrained=state is None).cuda()
    if done.exists():
        completed=json.loads(done.read_text())
        if sha256(best)!=completed['checkpoint_sha256']:raise ValueError('Completed checkpoint changed')
        model.load_state_dict(torch.load(best,map_location='cpu',weights_only=True)['model'])
        print(arm,': completed checkpoint found; skip training.');return model.eval(),aux
    head=list(model.classifier.parameters());ids={id(p) for p in head};body=[p for p in model.parameters() if id(p) not in ids]
    optimizer=torch.optim.AdamW([dict(params=body,lr=cfg['backbone_lr']),dict(params=head,lr=cfg['head_lr'])],weight_decay=cfg['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=cfg['epochs'],eta_min=1e-6)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024)
    start=1;history=[];best_key=(-1.,-1.);stale=0
    if state:
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler']);scaler.load_state_dict(state['scaler'])
        start=state['epoch']+1;history=state['history'];best_key=tuple(state['best_key']);stale=state['stale']
        random.setstate(state['python_rng']);torch.set_rng_state(state['torch_rng']);generator.set_state(state['loader_rng'])
        nr=state['numpy_rng'];np.random.set_state((nr[0],np.array(nr[1],dtype=np.uint32),nr[2],nr[3],nr[4]));torch.cuda.set_rng_state_all(state['cuda_rng'])
    del state
    weights=torch.tensor(pw,dtype=torch.float32,device='cuda')
    for epoch in range(start,cfg['epochs']+1):
        if stale>=cfg['patience']:break
        begin=time.monotonic();warmup=epoch<=cfg['warmup_epochs']
        for p in body:p.requires_grad_(not warmup)
        model.train()
        # Preserve CXR-pretraining normalization statistics with modest batch size.
        for module in model.modules():
            if isinstance(module,nn.modules.batchnorm._BatchNorm):module.eval()
        total=0.;updates=0;skipped=0;consecutive=0;rows_used=0
        for x,y,a,m,w,_,_ in tqdm(loader(train,images,aux,cfg,True,generator),desc=f'{arm} {epoch}/{cfg["epochs"]}',mininterval=5):
            optimizer.zero_grad(set_to_none=True);x=x.cuda(non_blocking=True);y=y.cuda();a=a.cuda();m=m.cuda();w=w.cuda()
            with torch.autocast('cuda',dtype=torch.float16):output=model(x)
            loss=multitask_loss(output,y,a,m,w,weights,with_aux,cfg)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss; no invalid update applied')
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            parameters=[p for p in model.parameters() if p.grad is not None]
            if not all(bool(torch.isfinite(p.grad).all()) for p in parameters):
                scaler.step(optimizer);scaler.update();skipped+=1;consecutive+=1
                if consecutive>=8:raise RuntimeError('Repeated AMP overflow; last completed epoch is preserved')
                continue
            nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True);scaler.step(optimizer);scaler.update()
            updates+=1;consecutive=0;total+=float(loss.detach())*len(x);rows_used+=len(x)
        if not updates:raise RuntimeError('No finite updates')
        prediction=predict(model,val,images,aux,cfg);point=operating_point(prediction.target,prediction.probability)
        key=(-point['worst_class_error'],point['average_precision']);scheduler.step()
        row=dict(epoch=epoch,train_images=len(train),updated_images=rows_used,loss=total/rows_used,branch_recall=point['recall'],branch_specificity=point['specificity'],branch_ap=point['average_precision'],seconds=time.monotonic()-begin,amp_skipped_batches=skipped)
        history.append(row)
        if key>best_key:
            best_key=key;stale=0;atomic_save(best,dict(model=model.state_dict(),receipt=receipt,epoch=epoch,selection=row))
        else:stale+=1
        nr=np.random.get_state()
        atomic_save(last,dict(model=model.state_dict(),receipt=receipt,epoch=epoch,optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),history=history,best_key=best_key,stale=stale,
            python_rng=random.getstate(),torch_rng=torch.get_rng_state(),loader_rng=generator.get_state(),numpy_rng=(nr[0],nr[1].tolist(),nr[2],nr[3],nr[4]),cuda_rng=torch.cuda.get_rng_state_all()))
        pd.DataFrame(history).to_csv(run/'public/training_history.csv',index=False);print(row,flush=True)
        if epoch==start:
            print('Measured epoch minutes:',round(row['seconds']/60,1),'; remaining-epoch upper count:',cfg['epochs']-epoch,'(later fine-tuning epochs may be slower)',flush=True)
    saved=torch.load(best,map_location='cpu',weights_only=True);model.load_state_dict(saved['model'])
    write_json(done,dict(epoch=saved['epoch'],checkpoint_sha256=sha256(best),stopped_after_epoch=history[-1]['epoch'],selection=saved['selection'],device=torch.cuda.get_device_name(0),torch_version=str(torch.__version__)))
    return model.eval(),aux
