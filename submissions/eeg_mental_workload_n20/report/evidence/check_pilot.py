"""Private input directory with six EDF. Prints only aggregate QA. EDF parser from N20 Add-on 01."""
from pathlib import Path
from datetime import datetime
from fractions import Fraction
import hashlib,sys
import numpy as np
from scipy.signal import butter,sosfiltfilt,resample_poly,welch
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
C_STEW_CHANNELS = ["AF3","F7","F3","FC5","T7","P7","O1","O2","P8","T8","FC6","F4","F8","AF4"]
C_SCALP = set(C_STEW_CHANNELS+["C3","C4","Cz","Fz","Fp1","Fp2","Fpz","P3","P4","Pz","Oz","A1","A2"])
def c_edf(blob):
    # EDF 16-bit little endian, preserve EDF+D record onsets; no flatten across gaps.
    txt=lambda b:b.decode("ascii",errors="replace").strip()
    h=blob[:256]
    if len(h)<256 or txt(h[:8])!="0":raise ValueError("Only standard 16-bit EDF/EDF+ supported")
    hdr=int(txt(h[184:192]));kind=txt(h[192:236]);duration=float(txt(h[244:252]));n=int(txt(h[252:256]))
    if duration<=0 or hdr<256+256*n:raise ValueError("Invalid EDF header")
    k=256;cols=[]
    for w in (16,80,8,8,8,8,8,80,8,32):
        cols.append([txt(blob[k+i*w:k+(i+1)*w]) for i in range(n)]);k+=n*w
    labels=cols[0];sp=np.array([int(s) for s in cols[8]]);idx=np.r_[0,np.cumsum(sp)]
    recbytes=2*int(sp.sum());payload=len(blob)-hdr
    if payload<0 or payload%recbytes:raise ValueError("Incomplete EDF data record")
    nr=payload//recbytes
    count=int(txt(h[236:244]))
    if count not in (-1,nr):raise ValueError("Record count mismatch")
    d=np.frombuffer(blob[hdr:],dtype="<i2").reshape(nr,-1)
    annidx=[j for j,l in enumerate(labels) if l.lower()=="edf annotations"]
    events=[];onsets=[]
    for r in range(nr):
        first=[]
        for j in annidx:
            raw=d[r,idx[j]:idx[j+1]].astype("<i2",copy=False).tobytes()
            for tal in raw.split(b"\x00"):
                parts=tal.split(b"\x14")
                if len(parts)<2:continue
                t=parts[0].split(b"\x15")
                try:a=float(t[0]);length=float(t[1]) if len(t)>1 and t[1] else None
                except ValueError:continue
                if not first:first.append(a)
                for val in parts[1:]:
                    if val:events.append(dict(onset_s=a,duration_s=length,description=val.decode("utf-8",errors="replace")))
        if annidx and not first:raise ValueError("EDF+ missing record clock")
        onsets.append(first[0] if first else r*duration)
    onsets=np.array(onsets)
    if np.any(np.diff(onsets)<duration-1e-5):raise ValueError("Overlapping EDF record clock")
    cuts=np.r_[0,np.where(abs(np.diff(onsets)-duration)>1e-5)[0]+1,nr]
    runs=[(int(a),int(b),float(onsets[a]),float(onsets[b-1]+duration)) for a,b in zip(cuts[:-1],cuts[1:])]
    signals={};digital={};rates={};units={};rails={}
    for j,ch in enumerate(labels):
        if j in annidx or ch not in C_SCALP:continue
        if ch in signals:raise ValueError("Duplicate EDF channel label "+ch)
        unit=cols[2][j].replace("µ","u").replace("μ","u").strip().lower()
        scale={"uv":1.0,"mv":1000.0,"v":1e6}.get(unit)
        if scale is None:continue
        pmin,pmax,dmin,dmax=map(float,[cols[3][j],cols[4][j],cols[5][j],cols[6][j]])
        if dmax<=dmin or pmax==pmin:continue  # negative gain (physical max < min) is valid; preserve polarity
        dig=d[:,idx[j]:idx[j+1]].copy()
        signals[ch]=((dig.astype(float)-dmin)*(pmax-pmin)/(dmax-dmin)+pmin)*scale
        digital[ch]=dig;rates[ch]=sp[j]/duration;units[ch]=cols[2][j];rails[ch]=(dmin,dmax)
    return dict(kind=kind,n_signals=n-len(annidx),duration=duration,record_onsets=onsets,runs=runs,
        signals=signals,digital=digital,rates=rates,units=units,rails=rails,events=events,sha256=hashlib.sha256(blob).hexdigest())

C_SCHEDULE={1:0,2:1,3:1,4:0,5:0,6:1}  # ảnh lịch; chỉ là gợi ý khi file map đã xác nhận
files=[p.read_bytes() for p in Path(sys.argv[1]).glob('*.edf')]
assert len(files)==6
assert len({hashlib.sha256(b).digest() for b in files})==6
files.sort(key=lambda b: datetime.strptime(b[168:184].decode(),'%d.%m.%y%H.%M.%S'))
channels=['F7','F3','F4','F8']
features=[]; groups=[]
for i,b in enumerate(files,1):
    r=c_edf(b)
    print('segments',[(round(a-r['runs'][0][2],4),round(b-r['runs'][0][2],4)) for _,_,a,b in r['runs']])
    lo,hi,start,end=r['runs'][0]
    assert end-start>=170
    markers=[e['onset_s']-start for e in r['events'] if e['description']=='Game 1']
    fs,={r['rates'][c] for c in channels}
    scale=Fraction(128/fs).limit_denominator()
    x=np.column_stack([r['signals'][c][lo:hi].ravel() for c in channels])
    x=resample_poly(x,scale.numerator,scale.denominator,axis=0)[60*128:170*128]
    assert len(x)==110*128 and np.isfinite(x).all()
    y=sosfiltfilt(butter(4,(1,40),btype='bandpass',fs=128,output='sos'),x-x.mean(axis=0),axis=0)
    windows=lambda z: np.stack([z[j:j+512] for j in range(0,len(z)-511,256)])
    ep=windows(y)
    ptp=np.ptp(ep,axis=1)
    keep=(ptp<=5*np.median(ptp,axis=0)).all(axis=1)&(np.ptp(windows(x),axis=1)>0).all(axis=1)
    # First segment length only. All segments are shown above.
    print("trial, format, Hz, first_run_s, markers_total, markers_in_interval, candidates, kept, rejected_starts_s")
    print(i,r['kind'],fs,round(end-start,3),len(markers),sum(60<=s<170 for s in markers),len(ep),keep.sum(),60+2*np.flatnonzero(~keep))
    f,P=welch(ep[keep],fs=128,nperseg=128,noverlap=64,axis=1,window='hann')
    def power(a,b):
        m=(f>=a)&(f<b)
        return np.trapezoid(P[:,m,:],f[m],axis=1)
    total=power(1,30)
    features.append(np.column_stack([v for bp in [power(4,8),power(8,12),power(12,30)] for v in (np.log10(bp),bp/total)]))
    groups.extend([i]*int(keep.sum()))
X=np.vstack(features)
labels=np.array([C_SCHEDULE[t] for t in groups])
scores=[]
for pair in [(1,2),(4,3),(5,6)]:
    test=np.isin(groups,pair)
    model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000))
    train = np.logical_not(test)
    assert not set(np.array(groups)[train]).intersection(np.array(groups)[test])
    model.fit(X[train],labels[train])
    scores.append(roc_auc_score(labels[test],model.predict_proba(X[test])[:,1]))
print(scores,np.mean(scores))
