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
# Exact interventional SHAP for logistic regression on the log-odds scale
import matplotlib.pyplot as plt
f=d.subject.map(pd.read_csv(root.parent/'evidence/folds.csv').set_index('subject').test_fold).to_numpy()
assert set(f)==set(range(8))
X=d[base].to_numpy()
shap=np.zeros_like(X)
b=np.zeros(len(d))
s=np.zeros(len(d))
for k in range(8):
    tr,te=f!=k,f==k
    assert set(g[tr]).isdisjoint(g[te])
    scaler=StandardScaler().fit(X[tr])
    train=scaler.transform(X[tr])
    val=scaler.transform(X[te])
    lr=LogisticRegression(max_iter=3000,C=1).fit(train,y[tr])
    mu=train.mean(axis=0)
    b[te]=lr.intercept_[0]+mu@lr.coef_[0]
    shap[te]=(val-mu)*lr.coef_[0]
    s[te]=lr.decision_function(val)
err=abs(b+shap.sum(axis=1)-s).max()
print('Max residual',err,'AUC',roc_auc_score(y,s))
assert err<1e-10 and abs(roc_auc_score(y,s)-0.8870156209522687)<1e-7
fig,axs=plt.subplots(4,2,figsize=(12,13))
fig.subplots_adjust(left=.12,right=.96,top=.88,bottom=.055,wspace=.57,hspace=.73)
fig.suptitle('STEW   /   Giải thích 7 dự đoán ngoài tập huấn luyện',fontsize=19,y=.974,weight='bold',color='#15304a')
fig.text(.5,.923,'5 đóng góp SHAP lớn nhất mỗi cửa sổ  •  Đơn vị log-odds  •  Ngưỡng phân lớp 0',ha='center',fontsize=12)
used=set()
rows=[]
for ax,kind in zip(axs.flat,['TP']*3+['FP']*2+['FN']*2):
    idx=np.where((y==(kind!='FP')) & ((s>=0)==(kind!='FN')))[0]
    order=idx[np.argsort(abs(s[idx]-np.median(s[idx])),kind='stable')]
    i=next(j for j in order if g[j] not in used)
    used.add(g[i])
    tag=kind+str(len(rows)+1)
    rows.append(dict(case=tag,csv_line=i+2,fold=f[i],label=y[i],prediction=int(s[i]>=0),background=b[i],logit=s[i],**dict(zip(base,shap[i]))))
    top=np.argsort(abs(shap[i]))[-5:]
    v=shap[i,top]
    ax.barh(range(5),v,color=np.where(v>0,'#007b78','#b94b2c'))
    ax.set_yticks(range(5),[base[j] for j in top],fontsize=9)
    ax.set_title(f'{tag}   •   Dòng {i+2}   •   Điểm {s[i]:+.2f}',loc='left',weight='bold',color='#15304a')
    ax.axvline(0,color='#526479',lw=.9)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=5)
    print(tag,i+2,round(s[i],3),[(base[j],round(float(shap[i,j]),3)) for j in top[::-1][:2]])
lim=1.1*max(abs(ax.get_xlim()[k]) for ax in list(axs.flat)[:-1] for k in (0,1))
for ax in list(axs.flat)[:-1]:ax.set_xlim(-lim,lim)
ax=axs.flat[-1]
ax.axis('off')
for j,(t,c) in enumerate([('Xanh  •  Đẩy điểm về High','#007b78'),('Cam  •  Đẩy điểm về Low','#b94b2c'),('TP đúng High   /   FP báo nhầm High','#15304a'),('FN bỏ sót High','#15304a'),('Điểm = nền + tổng cả 84 đóng góp','#15304a')]):
    ax.text(0,.88-j*.2,t,color=c,fontsize=11,transform=ax.transAxes)
fig.savefig(root/'shap_cases.png',dpi=160)
pd.DataFrame(rows).to_csv(root/'shap_cases.csv',index=False)
