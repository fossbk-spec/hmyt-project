"""Tiny synthetic ICBHI-like dataset (noise audio, fake labels) to check that the pipeline runs end to end.
It carries NO scientific information: never report numbers computed on it.
Usage: python make_synthetic_data.py synth   ->   folder ./synth"""
import numpy as np, soundfile as sf, os, random, sys
OUT = sys.argv[1] if len(sys.argv) > 1 else "synth"
random.seed(0); np.random.seed(0)
d=f"{OUT}/audio_and_txt_files"; os.makedirs(d,exist_ok=True)
devs=["AKGC417L","Litt3200","LittC2SE","Meditron"]
split=[]; diag=[]
pid=101
for di,dev in enumerate(devs):
    for k in range(5):
        p=pid; pid+=1; diag.append(f"{p}\tCOPD" if k%2==0 else f"{p}\tHealthy")
        stem=f"{p}_1b1_Al_sc_{dev}"
        sr=4000 if di%2 else 44100
        y=np.random.randn(sr*18).astype("float32")*0.05
        sf.write(f"{d}/{stem}.wav",y,sr)
        with open(f"{d}/{stem}.txt","w") as f:
            t=0
            for c in range(8):
                f.write(f"{t:.3f}\t{t+2:.3f}\t{random.randint(0,1)}\t{random.randint(0,1)}\n"); t+=2.1
        split.append(f"{stem}\t{'train' if k<3 else 'test'}")
# Mô phỏng chồng lấn đã biết của official split: bệnh nhân 156 có một bản ghi ở train và một ở test
for stem, part in (("156_2b1_Pr_sc_Meditron", "train"), ("156_3b1_Al_sc_Meditron", "test")):
    y=np.random.randn(4000*18).astype("float32")*0.05
    sf.write(f"{d}/{stem}.wav",y,4000)
    with open(f"{d}/{stem}.txt","w") as f:
        for c in range(8):
            f.write(f"{c*2.1:.3f}\t{c*2.1+2:.3f}\t{random.randint(0,1)}\t{random.randint(0,1)}\n")
    split.append(f"{stem}\t{part}")
diag.append("156\tCOPD")
open(f"{OUT}/ICBHI_challenge_train_test.txt","w").write("\n".join(split)+"\n")
open(f"{OUT}/ICBHI_Challenge_diagnosis.txt","w").write("\n".join(diag)+"\n")
