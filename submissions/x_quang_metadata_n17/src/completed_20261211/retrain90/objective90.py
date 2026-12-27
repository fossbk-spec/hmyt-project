"""Frozen dual-error objective. Neither accuracy nor threshold tuning can substitute for it."""
import numpy as np
from sklearn.metrics import roc_curve,roc_auc_score,average_precision_score

def validate(y,p):
    y=np.asarray(y);p=np.asarray(p,float)
    if y.ndim!=1 or p.shape!=y.shape or set(np.unique(y))!={0,1} or not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all():
        raise ValueError('Both binary classes and finite probabilities required')
    return y.astype(int),p

def metrics(y,p,threshold):
    y,p=validate(y,p);z=p>=threshold
    tp=int(((y==1)&z).sum());fn=int(((y==1)&~z).sum());fp=int(((y==0)&z).sum());tn=int(((y==0)&~z).sum())
    recall=tp/(tp+fn);specificity=tn/(tn+fp)
    return dict(images=len(y),positive_images=int(y.sum()),threshold=float(threshold),tp=tp,fn=fn,fp=fp,tn=tn,
        recall=recall,specificity=specificity,fnr=1-recall,fpr=1-specificity,
        accuracy=(tp+tn)/len(y),precision=tp/(tp+fp) if tp+fp else 0.,
        worst_class_error=max(1-recall,1-specificity),target_met=bool(recall>=.9 and specificity>=.9),
        roc_auc=float(roc_auc_score(y,p)),average_precision=float(average_precision_score(y,p)))

def operating_point(y,p,*,mode='balanced'):
    y,p=validate(y,p);fpr,tpr,cuts=roc_curve(y,p,drop_intermediate=False)
    finite=np.isfinite(cuts)&(cuts<=1);fpr=fpr[finite];tpr=tpr[finite];cuts=cuts[finite]
    if mode=='recall90':
        eligible=np.flatnonzero(tpr>=.9);i=int(eligible[np.argmin(fpr[eligible])])
    elif mode=='balanced':
        # Minimise maximum(FNR,FPR); deterministic tie-break: sum errors then higher threshold.
        i=int(np.lexsort((-cuts,fpr+1-tpr,np.maximum(fpr,1-tpr)))[0])
    else:raise ValueError('Unknown operating-point mode')
    cut=float(cuts[i]);lower=p[p<cut]
    # Mid-gap cutoff preserves ROC counts and avoids decimal round-trip/batch precision ties.
    if len(lower):cut=float((cut+float(lower.max()))/2)
    return metrics(y,p,cut)
