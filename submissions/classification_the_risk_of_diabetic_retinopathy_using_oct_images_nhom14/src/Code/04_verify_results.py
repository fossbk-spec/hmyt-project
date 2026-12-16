"""Kiem tra nhat quan noi bo cua results/: tinh lai TB +/- SD (SD mau, ddof=1) tu AUC tung seed
va doi chieu voi bang tong hop da ghi (Bang 4.4, 4.9, 4.15 cua bao cao).
Chay:  python src/Code/04_verify_results.py   (can: pandas, numpy)
Luu y: day chi kiem tra phep tinh tren cac so da chep tu bao cao; no KHONG thay the viec chay lai
huan luyen. Dau ra goc (results_*.zip) nam tren Drive cua nhom, xem results/README.md."""
import os, sys
import numpy as np, pandas as pd

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results')
bad = 0

def chk(name, got, want, tol=0.006):
    global bad
    ok = abs(got - want) <= tol
    bad += (not ok)
    print(('OK  ' if ok else 'LECH'), name, f'tinh lai={got:.3f}', f'bang tong hop={want}')

slo = pd.read_csv(f'{R}/fairvision_slo_auc_per_seed.csv')
sumy = pd.read_csv(f'{R}/fairvision_slo_results.csv').set_index('config')
for cfg, g in slo.groupby('config'):
    chk(f'SLO {cfg} mean', g.test_auc_pct.mean(), sumy.loc[cfg, 'test_auc_mean'])
    chk(f'SLO {cfg} sd', g.test_auc_pct.std(ddof=1), sumy.loc[cfg, 'test_auc_sd'])

oct3 = pd.read_csv(f'{R}/fairvision_oct3d_auc_per_seed.csv')
want = {'r3d18_kinetics_baseline': (94.98, 0.23), 'r3d18_kinetics_fis_c05': (95.35, 0.21), 'r3d18_scratch': (93.28, 0.21)}
for cfg, g in oct3.groupby('config'):
    chk(f'OCT {cfg} mean', g.test_auc_pct.mean(), want[cfg][0])
    chk(f'OCT {cfg} sd', g.test_auc_pct.std(ddof=1), want[cfg][1])

fu = pd.read_csv(f'{R}/fairvision_fusion_results.csv')
for cfg, g in fu.groupby('oct3d_config'):
    print(f'FUSION {cfg}: 3D {g.auc_3d_alone.mean():.2f} | TB trong so {g.auc_weighted_avg.mean():.2f} | xep chong {g.auc_stacking.mean():.2f} (sd {g.auc_stacking.std(ddof=1):.2f})')
chk('FUSION baseline stacking mean', fu[fu.oct3d_config == 'baseline'].auc_stacking.mean(), 95.33)
chk('FUSION fis stacking mean', fu[fu.oct3d_config == 'fis_c05'].auc_stacking.mean(), 95.64)
print('TONG: ', 'tat ca khop' if not bad else f'{bad} muc lech')
sys.exit(1 if bad else 0)
