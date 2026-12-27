"""Train new DenseNet/EfficientNet task weights; no historical predictions are read."""
from pathlib import Path
import random,time,math
import numpy as np,pandas as pd,torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms
from torchvision.models import densenet121,DenseNet121_Weights,efficientnet_b0,EfficientNet_B0_Weights
from PIL import Image
from tqdm.auto import tqdm
from fusion_protocol import TARGET,sha256,write_json
from objective90 import operating_point

class Records(Dataset):
    def __init__(self,frame,images,training=False):
        self.frame=frame.reset_index(drop=True);self.images=Path(images)
        geometry=[transforms.Resize((224,224))]
        if training:geometry+=[transforms.RandomAffine(degrees=3,translate=(.02,.02))]
        self.transform=transforms.Compose([*geometry,transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    def __len__(self):return len(self.frame)
    def __getitem__(self,i):
        row=self.frame.iloc[i]
        with Image.open(self.images/row.cxr_filename) as im:x=self.transform(im.convert('RGB'))
        y=torch.tensor([row[TARGET],row.slvh,row.dlv],dtype=torch.float32)
        return x,y,np.float32(row.get('patient_weight',1.)),str(row.patient_id),str(row.cxr_filename)

def build_model(architecture,pretrained=True):
    if architecture=='densenet121':
        model=densenet121(weights=DenseNet121_Weights.DEFAULT if pretrained else None,drop_rate=.1)
        model.classifier=nn.Linear(1024,3)
    elif architecture=='efficientnet_b0':
        model=efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        model.classifier[-1]=nn.Linear(1280,3)
    else:raise ValueError('Unknown architecture')
    return model

def supervised_loss(logits,labels,weights,pos_weight):
    if logits.shape!=labels.shape or logits.ndim!=2 or logits.shape[1]!=3:raise ValueError('Need composite,SLVH,DLV outputs')
    if not torch.isfinite(labels).all() or not ((labels==0)|(labels==1)).all():raise ValueError('Bad labels')
    if not torch.equal(labels[:,0],torch.maximum(labels[:,1],labels[:,2])):raise ValueError('Composite mismatch')
    bce=F.binary_cross_entropy_with_logits(logits.float(),labels.float(),pos_weight=pos_weight.float(),reduction='none')
    per_row=bce[:,0]+.25*(bce[:,1]+bce[:,2])
    return (per_row*weights.float()).mean()

def worker_seed(_):
    seed=torch.initial_seed()%2**32;random.seed(seed);np.random.seed(seed)

def make_loader(frame,images,config,training=False,generator=None):
    return DataLoader(Records(frame,images,training),batch_size=config['batch_size'],shuffle=training,
        num_workers=config['workers'],pin_memory=torch.cuda.is_available(),persistent_workers=False,
        worker_init_fn=worker_seed,generator=generator)

@torch.inference_mode()
def predict(model,frame,images,config):
    model.eval();device=next(model.parameters()).device;rows=[]
    for x,y,w,patients,files in make_loader(frame,images,config):
        p=torch.sigmoid(model(x.to(device))).float().cpu().numpy()
        if not np.isfinite(p).all():raise RuntimeError('Nonfinite prediction')
        rows.extend(dict(patient_id=str(a),cxr_filename=str(b),target=int(t[0]),probability=float(s[0]),slvh_probability=float(s[1]),dlv_probability=float(s[2])) for a,b,t,s in zip(patients,files,y,p))
    return pd.DataFrame(rows)

def atomic_save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');torch.save(value,tmp);tmp.replace(path)

def train_arm(manifest,images,run,config,*,resume=False,pretrained=True,allow_cpu=False):
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type=='cpu' and not allow_cpu:raise RuntimeError('Full training requires GPU. Select T4 in Colab.')
    run=Path(run);(run/'models').mkdir(parents=True,exist_ok=True);(run/'public').mkdir(exist_ok=True)
    if set(manifest.role)-{'train','branch_val','fusion_fit','calibration','threshold','historical_test'} or manifest.groupby('patient_id').role.nunique().max()!=1:raise ValueError('Invalid roles/patient overlap')
    training=manifest[manifest.role.eq('train')].copy();val=manifest[manifest.role.eq('branch_val')]
    if training[TARGET].nunique()!=2 or val[TARGET].nunique()!=2:raise ValueError('Both classes required')
    training['patient_weight']=1/training.groupby('patient_id').patient_id.transform('size')
    training.patient_weight/=training.patient_weight.mean()
    y=training[[TARGET,'slvh','dlv']].to_numpy(float);w=training.patient_weight.to_numpy()
    positives=(w[:,None]*y).sum(0);negatives=(w[:,None]*(1-y)).sum(0)
    if (positives==0).any() or (negatives==0).any():raise ValueError('All three training tasks need both classes')
    pw=np.sqrt(negatives/positives).clip(1,4) if config['loss']=='sqrt_balanced' else np.ones(3)
    receipt=dict(config,pretrained=pretrained,source_sha256=sha256(__file__),objective_sha256=sha256(Path(__file__).with_name('objective90.py')),
        cohort_sha256=__import__('hashlib').sha256(manifest[['patient_id','cxr_filename','role',TARGET,'slvh','dlv']].sort_values(['patient_id','cxr_filename']).to_csv(index=False,lineterminator='\n').encode('utf-8')).hexdigest(),
        torch_version=str(torch.__version__),device=str(device))
    last=run/'models/last.pt';best=run/'models/best.pt'
    state=torch.load(last,map_location='cpu',weights_only=True) if resume and last.exists() else None
    if resume and state is None:raise FileNotFoundError('No last checkpoint to resume')
    if last.exists() and not resume:raise FileExistsError('Training run exists; set RESUME=True or use a new RUN_ID')
    if state and state['receipt']!=receipt:raise ValueError('Resume source/config/cohort/runtime differs')
    seed=config['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(seed)
    generator=torch.Generator().manual_seed(seed)
    model=build_model(config['architecture'],pretrained=pretrained and state is None).to(device)
    head=list(model.classifier.parameters());head_ids={id(p) for p in head}
    backbone=[p for p in model.parameters() if id(p) not in head_ids]
    optimizer=torch.optim.AdamW([{'params':backbone,'lr':config['backbone_lr']},{'params':head,'lr':config['head_lr']}],weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=config['epochs'],eta_min=1e-6)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda',init_scale=1024.)
    history=[];best_key=(-1.,-1.);stale=0;start=1
    if state:
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler']);scaler.load_state_dict(state['scaler'])
        history=state['history'];best_key=tuple(state['best_key']);stale=state['stale'];start=state['epoch']+1
        random.setstate(state['python_rng']);torch.set_rng_state(state['torch_rng']);generator.set_state(state['loader_rng'])
        nr=state['numpy_rng'];np.random.set_state((nr[0],np.array(nr[1],dtype=np.uint32),nr[2],nr[3],nr[4]))
        if device.type=='cuda':torch.cuda.set_rng_state_all(state['cuda_rng'])
    write_json(run/'public/training_config.json',dict(receipt,positive_weights=pw.tolist(),patient_weighting='inverse train examinations per patient, mean1'))
    weights=torch.tensor(pw,dtype=torch.float32,device=device);trainloader=make_loader(training,images,config,True,generator)
    for epoch in range(start,config['epochs']+1):
        if stale>=config['patience']:break
        begin=time.monotonic();warmup=epoch<=config['warmup_epochs']
        for p in backbone:p.requires_grad_(not warmup)
        model.train()
        if warmup:model.features.eval()
        total=0.;skipped=0;consecutive=0;updates=0
        for x,labels,row_weights,_,_ in tqdm(trainloader,desc=f"{config['architecture']} epoch {epoch}/{config['epochs']}",mininterval=5):
            optimizer.zero_grad(set_to_none=True);x=x.to(device);labels=labels.to(device);row_weights=row_weights.to(device)
            with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):logits=model(x)
            loss=supervised_loss(logits,labels,row_weights,weights)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss; inspect inputs/checkpoint; no invalid update applied')
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            trainable=[p for p in model.parameters() if p.grad is not None]
            finite=all(bool(torch.isfinite(p.grad).all()) for p in trainable)
            if not finite:
                if device.type!='cuda':raise RuntimeError('Nonfinite FP32 gradients')
                scaler.step(optimizer);scaler.update();skipped+=1;consecutive+=1
                if consecutive>=8:raise RuntimeError('8 consecutive AMP overflows; last completed epoch preserved')
                continue
            torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
            scaler.step(optimizer);scaler.update();consecutive=0;updates+=1;total+=float(loss.detach())*len(x)
        if not updates:raise RuntimeError('No finite training update')
        prediction=predict(model,val,images,config);point=operating_point(prediction.target,prediction.probability,mode='recall90')
        key=(point['specificity'],point['average_precision']);scheduler.step()
        row=dict(epoch=epoch,loss=total/len(training),branch_specificity_at_recall90=point['specificity'],branch_recall=point['recall'],branch_ap=point['average_precision'],seconds=time.monotonic()-begin,amp_skipped_batches=skipped)
        history.append(row)
        if key>best_key:
            best_key=key;stale=0;atomic_save(best,dict(model=model.state_dict(),epoch=epoch,receipt=receipt,selection=row))
        else:stale+=1
        nr=np.random.get_state()
        atomic_save(last,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),epoch=epoch,
            history=history,best_key=best_key,stale=stale,receipt=receipt,python_rng=random.getstate(),torch_rng=torch.get_rng_state(),loader_rng=generator.get_state(),
            numpy_rng=(nr[0],nr[1].tolist(),nr[2],nr[3],nr[4]),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None))
        pd.DataFrame(history).to_csv(run/'public/training_history.csv',index=False);print(row,flush=True)
    saved=torch.load(best,map_location='cpu',weights_only=True);model.load_state_dict(saved['model'])
    write_json(run/'public/best_checkpoint.json',dict(epoch=saved['epoch'],checkpoint_sha256=sha256(best),selection=saved['selection']))
    return model.eval()
