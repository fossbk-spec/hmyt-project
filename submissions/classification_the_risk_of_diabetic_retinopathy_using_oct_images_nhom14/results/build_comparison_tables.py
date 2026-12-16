"""Sinh cac bang so sanh chi tiet trong results/ (CSV + markdown + Excel).

NGUON SO LIEU: chep tu cac bang cua bao cao (report/do_an_dr_slo_oct_nhom14.docx); cot `nguon` ghi so bang.
Moi con so TB +/- SD co AUC tung seed trong bao cao thi duoc TINH LAI tu tung seed (SD mau, ddof=1) va DOI CHIEU
voi gia tri bao cao in; chenh lech > 0.006 se in "LECH". Day KHONG thay the viec chay lai huan luyen: dau ra goc
(results_*.zip) nam tren Drive cua nhom.

Chay: python results/build_comparison_tables.py        (can: openpyxl neu muon xuat Excel)
"""
import csv, os, statistics as st, sys

OUT = os.path.dirname(os.path.abspath(__file__))
BAD = []

def mean_sd(v):
    return st.mean(v), (st.stdev(v) if len(v) > 1 else float('nan'))

def chk(name, vals, want_mean, want_sd=None, tol=0.006):
    m, s = mean_sd(vals)
    ok = abs(m - want_mean) <= tol and (want_sd is None or abs(s - want_sd) <= tol)
    if not ok: BAD.append(name)
    print(('OK   ' if ok else 'LECH '), name, f'tinh lai {m:.3f} +/- {s:.3f}', f'| bao cao {want_mean} +/- {want_sd}')
    return m, s

def f2(x): return '' if x is None else f'{x:.2f}'
def pm(m, s, d=2): return '' if m is None else (f'{m:.{d}f}' if s is None or s != s else f'{m:.{d}f} ± {s:.{d}f}')

TABLES = []   # (file_stem, title, note, header, rows)
def add(stem, title, note, header, rows):
    TABLES.append((stem, title, note, header, rows))

# ---------------------------------------------------------------- SLO per seed (Bang 4.3)
SLO = {
 'ImageNet norm 0.5, co TC': [82.82, 81.60, 83.28, 81.07, 84.30],
 'ImageNet norm 0.5, khong TC': [82.79, 83.30, 83.31, 80.86, 84.30],
 'MAE, co TC': [83.32, 83.62, 83.18, 82.12, 83.28],
 'MAE, khong TC': [83.38, 83.64, 83.11],
 'ImageNet norm sai, co TC': [81.39, 81.41, 79.98],
 'ImageNet norm sai, khong TC': [81.89, 80.55, 80.23],
}
SLO_PRINT = {  # Bang 4.4: mean, sd, ci_lo, ci_hi, AP mean, AP sd, best epoch, val AUC
 'ImageNet norm 0.5, co TC': (82.61, 1.30, 81.00, 84.23, 39.51, 1.72, 4.6, 86.70),
 'ImageNet norm 0.5, khong TC': (82.91, 1.27, 81.34, 84.49, 40.38, 1.87, 3.4, 86.63),
 'MAE, co TC': (83.10, 0.57, 82.39, 83.81, 44.20, 0.95, 8.8, 83.67),
 'MAE, khong TC': (83.38, 0.26, 82.72, 84.03, 44.07, 0.76, 8.0, 83.59),
 'ImageNet norm sai, co TC': (80.93, 0.82, 78.89, 82.96, 34.83, 1.17, 3.3, 82.32),
 'ImageNet norm sai, khong TC': (80.89, 0.88, 78.70, 83.07, 34.44, 1.84, 2.3, 82.20),
}
SLO_DESC = {
 'ImageNet norm 0.5, co TC': 'ViT-B ImageNet-21k->1k, 20 epoch, chuan hoa 0.5, co tang cuong do sang (cau hinh chinh)',
 'ImageNet norm 0.5, khong TC': 'Nhu tren, khong tang cuong',
 'MAE, co TC': 'ViT-B MAE, 20 epoch, co tang cuong',
 'MAE, khong TC': 'ViT-B MAE, 20 epoch, khong tang cuong',
 'ImageNet norm sai, co TC': 'Chuan hoa mean/std ImageNet (khong khop trong so augreg2); cau hinh da bi loai',
 'ImageNet norm sai, khong TC': 'Nhu tren, khong tang cuong',
}
print('== SLO (Bang 4.3 -> 4.4)')
SLOC = {}
for k, v in SLO.items():
    SLOC[k] = chk('SLO ' + k, v, SLO_PRINT[k][0], SLO_PRINT[k][1])

PAPER_SLO = (85.22, 0.21)
hdr = ['nguon', 'mo_hinh_giao_thuc', 'n_seed', 'auc_tb', 'auc_sd', 'auc_tb_cong_tru_sd', 'ci95_t_thap', 'ci95_t_cao',
       'hieu_so_voi_bai_goc_diem', 'ap_tb', 'ap_sd', 'epoch_tot_nhat_tb', 'auc_validation', 'so_thang_duoc', 'ghi_chu', 'ban_ghi']
rows = [['Bai goc [1] (Luo va cs, 2024)', 'ViT-B ImageNet co giam sat, 50 epoch, khong chuan hoa ImageNet, khong tang cuong',
         '', *PAPER_SLO, pm(*PAPER_SLO), '', '', '', '', '', '', '', 'Moc chinh', 'So lieu lay tu tep tong hop cua nhom, chua doi chieu toan van', 'Bang 4.8']]
for k, v in SLO.items():
    m, s = SLOC[k]; p = SLO_PRINT[k]
    rows.append(['Nhom 14 - ' + k, SLO_DESC[k], len(v), p[0], p[1], pm(p[0], p[1]), p[2], p[3],
                 round(p[0] - PAPER_SLO[0], 2), p[4], p[5], p[6], p[7], 'Co',
                 'Cau hinh da bi loai' if 'sai' in k else '', 'Bang 4.3, 4.4, 4.8'])
rows.append(['FAS [3] (Shi va cs, TVST 2025)', 'EfficientNet tren SLO (phu luc cua bai): 79 -> 81 khi them FAS', '', '', '', '79 -> 81', '', '', '', '', '', '', '', 'Khong', 'Mo hinh va cach chia khac', 'Bang 4.8'])
rows.append(['RED-Sphere [4] (2026)', 'Chi huan luyen tren nhom White, kiem tra Asian va Black, lr 1e-6', '', '', '', '55.54 -> 59.47 (TB 10 backbone)', '', '', '', '', '', '', '', 'Khong', 'Bao cao tu danh dau can doi chieu tieu de/tac gia', 'Bang 4.8'])
rows.append(['OcularBench [5] (2026)', 'Chia lai 70/15/15 theo benh nhan', '', '', '', 'chi bao cao accuracy, khong co AUC', '', '', '', '', '', '', '', 'Khong', '', 'Bang 4.8'])
add('so_sanh_slo_voi_bai_goc', 'So sanh SLO 2D (ViT-B) voi bai goc, AUC test (%)',
    'Hieu = AUC nhom - 85.22 (bai goc). Am = nhom thap hon bai goc. Bai goc dung 50 epoch, khong chuan hoa ImageNet, khong tang cuong; nhom dung 20 epoch (BC Muc 4.2.4). TB +/- SD tinh lai tu AUC tung seed (SD mau).',
    hdr, rows)

# ---------------------------------------------------------------- OCT 3D (Bang 4.9, 4.11)
OCT = {'Nhom 14 - r3d_18 Kinetics (baseline)': ([95.16, 94.72, 95.07], 94.98, 0.23),
       'Nhom 14 - r3d_18 Kinetics + FIS (c=0.5)': ([95.43, 95.12, 95.51], 95.35, 0.21),
       'Nhom 14 - r3d_18 khong pretrain': ([93.51, 93.10, 93.24], 93.28, 0.21)}
print('== OCT 3D (Bang 4.9)')
OCTC = {k: chk(k, v[0], v[1], v[2]) for k, v in OCT.items()}
PAPER_OCT = (92.22, 0.53)
hdr = ['nguon', 'mo_hinh_giao_thuc', 'n_seed', 'seed0', 'seed1', 'seed2', 'auc_tb', 'auc_sd', 'auc_tb_cong_tru_sd',
       'hieu_so_voi_bai_goc_diem', 'so_thang_duoc', 'ghi_chu', 'ban_ghi']
rows = [['Bai goc [1]', 'ResNet-18 kieu CIFAR -> 3D, khong pretrain, 50 epoch, chon epoch theo test', '', '', '', '', *PAPER_OCT, pm(*PAPER_OCT), '', 'Moc chinh', 'Co the lac quan vi chon epoch theo test', 'Bang 4.9, 4.11'],
        ['Eye Fairness [2] (ban nop ICLR)', 'Nhu tren + FIS; 10 epoch, lr 1e-4', '', '', '', '', 93.27, '', '93.27 (chung toc); 93.58 (thuoc tinh khac)', '', 'Gan bai', 'Ban nop hoi nghi', 'Bang 4.11'],
        ['FAS [3] ResNet-18 3D', 'Truoc -> sau FAS', '', '', '', '', '', '', '87.6 -> 88.9 (ES-AUC chung toc 80.5 -> 85.2)', '', 'Khong', 'FairVision30k, giao thuc khac', 'Bang 4.11'],
        ['FAS [3] DenseNet-121 3D', 'Truoc -> sau FAS', '', '', '', '', '', '', '91.4 -> 92.4 (ES-AUC 81.2 -> 86.7)', '', 'Khong', 'FairVision30k, giao thuc khac', 'Bang 4.11']]
notes = {'Nhom 14 - r3d_18 Kinetics (baseline)': 'Chon epoch theo validation; pretrain Kinetics khac bai',
         'Nhom 14 - r3d_18 Kinetics + FIS (c=0.5)': 'Cach dien giai FIS cua nhom',
         'Nhom 14 - r3d_18 khong pretrain': 'Gan bai nhat ve giao thuc (khong pretrain); 5 epoch, 3 seed'}
for k, (v, pmn, psd) in OCT.items():
    m, s = OCTC[k]
    rows.append([k, 'r3d_18, 5 epoch, bs 8, lr 1e-4, AMP, dau vao 64x128x128', 3, *v, round(m, 2), round(s, 2), pm(m, s), round(m - PAPER_OCT[0], 2), 'Mot phan' if 'khong pretrain' not in k else 'Gan nhat', notes[k], 'Bang 4.9, 4.11'])
add('so_sanh_oct3d_voi_bai_goc', 'So sanh OCT 3D voi bai goc, AUC test (%)',
    'Hieu = AUC nhom - 92.22 (bai goc). Bai goc chon epoch theo test nen co the lac quan; nhom chon theo validation, dung pretrain Kinetics (tru dong khong pretrain), dau vao 64x128x128 (BC Muc 4.2.5, Bang 4.26). SD mau tu 3 seed.',
    hdr, rows)

# ---------------------------------------------------------------- FIS: nhom vs bai (Bang 4.12 + 4.14)
hdr = ['chi_so_test', 'bai_goc_truoc_FIS', 'bai_goc_sau_FIS', 'bai_goc_hieu', 'nhom_baseline_tb_sd', 'nhom_FIS_tb_sd', 'nhom_hieu_theo_seed_0_1_2',
       'nhom_hieu_tb', 'nhom_ci95_thap', 'nhom_ci95_cao', 'ci_chua_0', 'cung_chieu_voi_bai', 'ban_ghi']
rows = [
 ['AUC tong', '', '', '', '94.98 ± 0.23', '95.35 ± 0.21', '+0.28; +0.39; +0.44', 0.37, -0.03, 0.79, 'Co', '', 'Bang 4.12'],
 ['ES-AUC chung toc', 81.97, 85.78, round(85.78 - 81.97, 2), '87.61 ± 0.77', '89.62 ± 0.56', '+3.09; +0.73; +2.22', 2.01, -0.47, 3.76, 'Co', 'Co', 'Bang 4.12, 4.14'],
 ['Mean PSD chung toc (%)', 5.07, 3.46, round(3.46 - 5.07, 2), '3.54 ± 0.46', '2.52 ± 0.22', '-1.88; -0.29; -0.87', -1.01, -1.79, 0.04, 'Co', 'Co', 'Bang 4.12, 4.14'],
 ['Max PSD chung toc (%)', '', '', '', '7.54', '5.91', '-3.33; -0.24; -1.33', -1.63, -3.84, 0.08, 'Co', '', 'Bang 4.12'],
 ['AUC nhom Black', 85.13, 87.29, round(87.29 - 85.13, 2), '89.2', '91.0', '+2.82; +1.17; +1.42', 1.81, 0.62, 3.33, 'Khong', 'Co', 'Bang 4.12, 4.14'],
 ['AUC nhom White', 93.91, 94.81, round(94.81 - 93.91, 2), '96.3', '96.3', '-0.20; +0.08; +0.24', 0.04, -0.36, 0.41, 'Co', 'Gan nhu khong doi', 'Bang 4.12, 4.14'],
 ['AUC nhom Asian (16 duong)', 95.94, 94.70, round(94.70 - 95.94, 2), '96.3', '95.5', '-2.51; +1.05; -1.12', -0.86, -2.59, 0.17, 'Co', 'Co (nhieu, 16 duong)', 'Bang 4.12, 4.14'],
 ['ES-AUC gioi (khong nham toi)', '', '', '', '', '', '+0.08; +0.80; +0.43', 0.44, -0.31, 1.33, 'Co', '', 'Bang 4.12'],
 ['ES-AUC dan toc (khong nham toi)', '', '', '', '', '', '+0.94; +0.90; +1.56', 1.13, -0.41, 3.13, 'Co', '', 'Bang 4.12'],
]
add('so_sanh_FIS_nhom_va_bai_goc', 'Tac dong cua Fair Identity Scaling (OCT 3D, thuoc tinh chung toc): nhom so voi bai goc',
    'Hieu theo seed va CI 95% bootstrap (1.000 lan) theo 3 seed ghep cap. Chi AUC nhom Black co CI khong chua 0; moi chi so cong bang tong hop (ES-AUC, PSD) co CI chua 0, nen khong ket luan co y nghia thong ke (BC Muc 4.2.6).',
    hdr, rows)

# ---------------------------------------------------------------- Ablation SLO (Bang 4.5, 4.7)
hdr = ['so_sanh_A_tru_B', 'n_seed', 'hieu_tb_diem', 'ci95_thap', 'ci95_cao', 'p_t', 'p_wilcoxon', 'p_holm', 'ket_luan', 'ban_ghi']
rows = [
 ['ImageNet 0.5 co TC - MAE co TC', 5, -0.49, -1.92, 0.94, 0.40, 0.44, 1.00, 'Khong khac biet do duoc (ANOVA p = 0.14)', 'Bang 4.5, 4.7'],
 ['ImageNet 0.5 khong TC - MAE co TC', 5, -0.19, -1.24, 0.86, 0.64, 0.63, 1.00, 'Khong khac biet', 'Bang 4.5'],
 ['ImageNet 0.5 khong TC - ImageNet 0.5 co TC', 5, 0.30, -0.68, 1.27, 0.44, 0.81, 1.00, 'Tang cuong khong tac dong do duoc', 'Bang 4.5, 4.7'],
 ['MAE khong TC - MAE co TC', 3, 0.01, -0.16, 0.17, 0.91, '', 1.00, 'Tang cuong khong tac dong do duoc', 'Bang 4.5, 4.7'],
 ['ImageNet 0.5 co TC - ImageNet norm sai co TC', 3, 1.64, -2.24, 5.52, 0.21, '', 1.00, 'Huong nhat quan, chua du y nghia', 'Bang 4.5'],
 ['ImageNet 0.5 khong TC - ImageNet norm sai khong TC', 3, 2.24, -0.66, 5.15, 0.08, '', 0.64, 'Huong nhat quan, chua du y nghia', 'Bang 4.5'],
 ['Chuan hoa dau vao (norm 0.5 - norm sai), gop', 3, 1.94, -0.77, 4.65, 0.09, '', '', '6/6 cap duong; DeLong seed 2: Holm 0.0125 va 0.021', 'Bang 4.7'],
 ['Epoch (MAE seed 0): 50 epoch - 20 epoch', 1, -0.07, '', '', '', '', '', '83.25 so voi 83.32; khong cai thien', 'Bang 4.7'],
]
add('so_sanh_ablation_slo', 'Ablation SLO: hieu AUC ghep cap theo seed (diem %)',
    'CI 95% theo phan phoi t; p Holm hieu chinh da so sanh. Voi n = 3 cac kiem dinh co cong suat thap (BC Muc 4.2.2).', hdr, rows)

hdr = ['so_sanh_A_tru_B', 'seed', 'hieu_diem', 'p_DeLong', 'p_Holm', 'ban_ghi']
rows = [
 ['ImageNet 0.5 co TC - MAE co TC', 0, -0.49, 0.61, 1.00, 'Bang 4.6'], ['', 1, -2.02, 0.081, 0.73, 'Bang 4.6'], ['', 2, 0.10, 0.91, 1.00, 'Bang 4.6'],
 ['ImageNet 0.5 khong TC - MAE co TC', 0, -0.52, 0.59, 1.00, 'Bang 4.6'], ['', 1, -0.33, 0.75, 1.00, 'Bang 4.6'], ['', 2, 0.13, 0.88, 1.00, 'Bang 4.6'],
 ['ImageNet norm sai - norm 0.5 (co TC)', 0, -1.43, 0.19, 1.00, 'Bang 4.6'], ['', 1, -0.19, 0.87, 1.00, 'Bang 4.6'], ['', 2, -3.29, 0.001, 0.0125, 'Bang 4.6'],
 ['ImageNet norm sai - norm 0.5 (khong TC)', 0, -0.91, 0.33, 1.00, 'Bang 4.6'], ['', 1, -2.75, 0.013, 0.13, 'Bang 4.6'], ['', 2, -3.08, 0.002, 0.021, 'Bang 4.6'],
 ['MAE - MAE (chay lai, cung seed)', 0, 0.04, 0.56, '', 'Bang 4.6'], ['', 1, 0.003, 0.51, '', 'Bang 4.6'], ['', 2, 0.002, 0.55, '', 'Bang 4.6'],
]
add('so_sanh_delong_slo_theo_seed', 'DeLong ghep cap tren cung 3.000 mau test, SLO',
    'Hieu AUC A - B (diem %). Chay lai MAE cung seed lech <= 0.04 diem: day la nhiem GPU khong tat dinh, can doc cac chenh lech khac voi nguong nay.', hdr, rows)

# ---------------------------------------------------------------- Cong bang SLO (Bang 4.30, 4.31, 4.32)
hdr = ['cau_hinh', 'asian_16_duong_tb', 'asian_sd', 'black_59_tb', 'black_sd', 'white_186_tb', 'white_sd', 'es_auc_chung_toc_tb', 'es_auc_sd',
       'mean_psd_tb', 'mean_psd_sd', 'max_psd_tb', 'max_psd_sd', 'es_auc_gioi_tb', 'es_auc_gioi_sd', 'es_auc_dan_toc_tb', 'es_auc_dan_toc_sd', 'ban_ghi']
F = [
 ('ImageNet norm 0.5, co TC', (69.2, 2.7), (76.8, 0.9), (84.5, 1.5), (68.21, 1.16), (7.68, 0.87), (18.55, 2.06), (79.75, 2.06), (79.13, 2.08)),
 ('ImageNet norm 0.5, khong TC', (70.7, 1.2), (77.3, 1.4), (84.7, 1.7), (69.38, 1.10), (6.98, 0.43), (16.81, 1.12), (80.18, 1.69), (79.63, 0.85)),
 ('MAE, co TC', (80.4, 2.6), (76.0, 0.6), (84.5, 0.8), (74.65, 1.70), (4.39, 0.49), (10.16, 1.39), (81.86, 0.39), (78.87, 1.58)),
 ('MAE, khong TC', (78.8, 1.8), (76.0, 0.6), (84.9, 0.6), (73.42, 0.72), (4.60, 0.26), (10.77, 1.27), (81.82, 0.45), (79.84, 0.96)),
 ('ImageNet norm sai, co TC', (69.0, 0.9), (76.2, 0.8), (82.3, 1.0), (68.55, 0.46), (6.72, 0.89), (16.43, 2.15), (80.10, 0.88), (76.97, 1.76)),
]
rows = [[c, *[x for t in vals for x in t], 'Bang 4.30'] for c, *vals in F]
add('so_sanh_cong_bang_slo_chung_toc', 'Cong bang SLO theo chung toc: AUC theo nhom va chi so tong hop (%; TB ± SD mau giua seed)',
    'Asian chi 16 ca duong trong test nen AUC Asian rat nhieu. MAE co mean PSD thap hon (4.39 so voi 7.68); theo Bang 4.30-4.31, khac biet nam o AUC Asian (80.4 so voi 69.2), con Black va White khong khac biet.',
    hdr, rows)

hdr = ['seed', 'asian_hieu_diem', 'asian_p', 'black_hieu_diem', 'black_p', 'white_hieu_diem', 'white_p', 'ban_ghi']
rows = [[0, -11.79, 0.021, 2.29, 0.38, -0.16, 0.87, 'Bang 4.31'], [1, -10.56, 0.012, 1.57, 0.57, -2.40, 0.075, 'Bang 4.31'],
        [2, -6.77, 0.066, -1.46, 0.48, 1.10, 0.27, 'Bang 4.31'], [3, -15.47, 0.007, 1.16, 0.67, -0.28, 0.84, 'Bang 4.31'],
        [4, -11.12, 0.007, 0.21, 0.94, 2.03, 0.088, 'Bang 4.31']]
am = [r[1] for r in rows]; m, s = mean_sd(am)
rows.append(['TB ± SD (tinh lai)', f'{m:.2f} ± {s:.2f}', '', f'{mean_sd([r[3] for r in rows[:5]])[0]:.2f} ± {mean_sd([r[3] for r in rows[:5]])[1]:.2f}', '',
             f'{mean_sd([r[5] for r in rows[:5]])[0]:.2f} ± {mean_sd([r[5] for r in rows[:5]])[1]:.2f}', '', 'tinh lai tu 5 seed'])
add('so_sanh_delong_slo_theo_chung_toc', 'DeLong ghep cap theo tung nhom chung toc: ImageNet norm 0.5 co TC - MAE co TC (hieu AUC, diem %)',
    'p chua hieu chinh da so sanh. Nhom Asian: ImageNet thap hon MAE o ca 5/5 seed (4/5 seed p < 0.05 chua hieu chinh); Black va White khong khac biet.', hdr, rows)

hdr = ['cau_hinh', 'black_do_nhay', 'black_do_dac_hieu', 'white_do_nhay', 'white_do_dac_hieu', 'chenh_do_nhay_black_tru_white', 'chenh_do_dac_hieu_black_tru_white', 'ban_ghi']
rows = [['SLO ImageNet norm 0.5, co TC', 81.4, 61.6, 73.9, 79.1, 7.5, -17.5, 'Bang 4.32'],
        ['SLO ImageNet norm 0.5, khong TC', 82.0, 59.9, 76.3, 76.7, 5.7, -16.8, 'Bang 4.32'],
        ['SLO MAE, co TC', 74.6, 62.8, 69.4, 80.7, 5.2, -17.9, 'Bang 4.32'],
        ['SLO MAE, khong TC', 72.3, 65.9, 68.3, 82.9, 4.0, -17.0, 'Bang 4.32'],
        ['OCT 3D baseline, seed 1', 76, 89, 82, 95, -6, -6, 'Bang 4.13'], ['OCT 3D baseline, seed 2', 81, 85, 88, 93, -7, -8, 'Bang 4.13'],
        ['OCT 3D FIS, seed 0', 85, 81, 92, 90, -7, -9, 'Bang 4.13'], ['OCT 3D FIS, seed 1', 85, 79, 93, 89, -8, -10, 'Bang 4.13'], ['OCT 3D FIS, seed 2', 88, 77, 93, 87, -5, -10, 'Bang 4.13']]
add('so_sanh_cong_bang_nguong_van_hanh', 'Cong bang tai nguong van hanh Youden chung (do nhay / do dac hieu, %)',
    'SLO: TB cac seed. OCT 3D: tung lan chay. Tu baseline sang FIS, do nhay tang va do dac hieu giam o ca Black va White; chenh lech Black - White van con (Bang 4.13).', hdr, rows)

# ---------------------------------------------------------------- Nguong Youden theo seed (Bang 4.27, 4.28)
def thr_table(stem, title, rowsd, printed_tb):
    hdr = ['seed', 'nguong', 'do_nhay', 'do_dac_hieu', 'bAcc', 'PPV', 'NPV', 'ban_ghi']
    rows = [[i, *r, 'Bang 4.27/4.28'] for i, r in enumerate(rowsd)]
    cols = list(zip(*rowsd))
    ms = [mean_sd(list(c)) for c in cols]
    for j, nm in enumerate(['nguong', 'do_nhay', 'do_dac_hieu', 'bAcc', 'PPV', 'NPV']):
        tol = 0.0006 if j == 0 else 0.06   # bao cao in 3 chu so (nguong) hoac 1 chu so thap phan
        ok = abs(ms[j][0] - printed_tb[j]) <= tol
        print('OK   ' if ok else 'LECH ', stem, nm, f'tinh lai {ms[j][0]:.3f} | bao cao {printed_tb[j]}')
        if not ok: BAD.append(stem + nm)
    rows.append(['TB (tinh lai)', *[round(a, 3 if j == 0 else 1) for j, (a, b) in enumerate(ms)], 'khop TB bao cao in'])
    rows.append(['SD mau (tinh lai)', *[round(b, 3 if j == 0 else 1) for j, (a, b) in enumerate(ms)], 'ddof=1'])
    rows.append(['TB ± SD', *[pm(a, b, 3 if j == 0 else 1) for j, (a, b) in enumerate(ms)], ''])
    add(stem, title, 'Nguong Youden chon tren validation roi ap len test (%); PPV thap (~20-25%) la he qua cua ty le duong ~8.7% (261/3.000).', hdr, rows)
print('== Nguong Youden')
thr_table('so_sanh_nguong_youden_slo_imagenet', 'Chi so tai nguong Youden, SLO ViT-B ImageNet norm 0.5 co TC (test, %)',
          [(0.025, 79.3, 72.8, 76.0, 21.7, 97.4), (0.045, 70.1, 77.5, 73.8, 22.9, 96.5), (0.009, 82.0, 70.1, 76.0, 20.7, 97.6), (0.006, 70.1, 78.4, 74.3, 23.6, 96.5), (0.063, 73.6, 78.9, 76.2, 25.0, 96.9)],
          (0.030, 75.0, 75.6, 75.3, 22.8, 97.0))
thr_table('so_sanh_nguong_youden_slo_mae', 'Chi so tai nguong Youden, SLO ViT-B MAE co TC (test, %)',
          [(0.089, 67.8, 80.6, 74.2, 25.0, 96.3), (0.068, 68.6, 80.0, 74.3, 24.6, 96.4), (0.078, 67.8, 80.9, 74.3, 25.2, 96.3), (0.013, 74.7, 71.4, 73.1, 20.0, 96.7), (0.048, 75.9, 72.6, 74.2, 20.9, 96.9)],
          (0.059, 71.0, 77.1, 74.0, 23.1, 96.5))

# ---------------------------------------------------------------- Hieu chuan (Bang 4.29)
hdr = ['cau_hinh', 'brier_tho', 'ece_tho', 'brier_platt', 'ece_platt', 'ece_giam_%', 'HL_p_platt', 'ban_ghi']
C = [('ImageNet norm sai, co TC', 0.0704, 0.037, 0.0680, 0.013, 0.035), ('ImageNet norm 0.5, co TC', 0.0719, 0.050, 0.0666, 0.018, 0.001),
     ('ImageNet norm 0.5, khong TC', 0.0680, 0.043, 0.0656, 0.017, 0.002), ('MAE, co TC', 0.0653, 0.032, 0.0627, 0.014, 0.022)]
rows = [[a, b, c, d, e, round((c - e) / c * 100, 1), g, 'Bang 4.29'] for a, b, c, d, e, g in C]
add('so_sanh_hieu_chuan_slo', 'Hieu chuan xac suat SLO truoc/sau Platt scaling (TB 3 seed, seed 0-2)',
    'Platt hoc tren validation. ECE giam ro nhung kiem dinh Hosmer-Lemeshow van co y nghia (p < 0.05) o ca 4 cau hinh, nen chua coi la hieu chuan tot; MAE co Brier tho tot nhat (0.0653). Chua co calibration slope/intercept.', hdr, rows)

# ---------------------------------------------------------------- Fusion (Bang 4.15)
print('== Fusion (Bang 4.15)')
FU = {'baseline': ([95.16, 94.72, 95.07], [95.56, 94.88, 95.21], [95.55, 95.06, 95.37]),
      'FIS c=0.5': ([95.43, 95.12, 95.51], [95.43, 95.42, 95.64], [95.66, 95.47, 95.78])}
W = {'baseline': [0.15, 0.05, 0.05], 'FIS c=0.5': [0.00, 0.10, 0.05]}
P = {'baseline': ((94.98, .23), 95.22, 95.33), 'FIS c=0.5': ((95.35, .21), 95.50, 95.64)}
PD = {'baseline': (['0.001', '<0.001', '<0.001'], ['<0.001', '0.002', '0.001']), 'FIS c=0.5': (['—', '<0.001', '<0.001'], ['<0.001', '<0.001', '0.007'])}
hdr = ['3D', 'seed', 'auc_3d_mot_minh', 'w_chon_tren_val', 'auc_trung_binh_trong_so', 'tang_so_voi_3d', 'p_delong_tb_trong_so', 'auc_xep_chong', 'tang_so_voi_3d_2', 'p_delong_xep_chong', 'ban_ghi']
rows = []
for k, (a, w, s_) in FU.items():
    for i in range(3):
        rows.append([k, i, a[i], W[k][i], w[i], round(w[i] - a[i], 2), PD[k][0][i], s_[i], round(s_[i] - a[i], 2), PD[k][1][i], 'Bang 4.15'])
    ma, sa = chk('3D ' + k, a, *P[k][0]); mw, sw = mean_sd(w); ms_, ss = mean_sd(s_)
    if abs(mw - P[k][1]) > .006 or abs(ms_ - P[k][2]) > .006: BAD.append('fusion ' + k)
    rows.append([k + ' - TB ± SD', '', pm(ma, sa), '', pm(mw, sw), f'+{mw - ma:.2f}', '', pm(ms_, ss), f'+{ms_ - ma:.2f}', '', 'tinh lai tu 3 seed'])
add('so_sanh_hop_nhat_slo_oct', 'Hop nhat muon SLO + OCT 3D: AUC test (%)',
    'p la DeLong ghep cap voi 3D mot minh. Muc tang trung binh chi +0.14 den +0.34 diem (p DeLong tung seed nho nhung muc tang nho). Xep chong tot nhat tren FIS: 95.64 ± 0.16.', hdr, rows)

# ---------------------------------------------------------------- OLIVES (Bang 4.16, 4.18-4.24)
hdr = ['nguon', 'giao_thuc', 'chi_so', 'ket_qua', 'so_thang_duoc', 'ban_ghi']
rows = [
 ['OLIVES [6] (bai goc)', 'B-scan lan dau va cuoi; chia theo mat, test 20 mat; ResNet-18 khong pretrain; muc B-scan', 'bAcc', '70.15 ± 4.69', 'Moc', 'Bang 4.20'],
 ['OLIVES [6]', 'MLP tren BCVA + CST', 'bAcc', '75.49 ± 1.98', 'Moc', 'Bang 4.20'],
 ['OLIVES [6]', 'MLP tren biomarker', 'bAcc', '79.87 ± 3.03', 'Moc', 'Bang 4.20'],
 ['OLIVES [6]', 'OCT + biomarker', 'bAcc', '82.33 ± 3.59', 'Moc', 'Bang 4.20'],
 ['Nhom 14', '5 fold theo benh nhan; ResNet-18 khong pretrain; muc volume; 1 seed', 'bAcc / AUC', '67.7 / 79.0 (nam trong ±1 SD cua bai)', 'Gan (khac muc va cach chia)', 'Bang 4.18, 4.20'],
 ['Nhom 14', 'ResNet-18 pretrain ImageNet; tat ca lan kham; 5 seed; muc volume', 'bAcc', '82.8 ± 1.7', 'Khong (pretrain, theo benh nhan)', 'Bang 4.18'],
 ['Nhom 14', 'Nhu tren', 'AUC volume', '90.55 ± 0.95 (gop 5 seed: 91.0 [86.0; 95.5])', 'Khong', 'Bang 4.18'],
 ['Nhom 14', 'Nhu tren', 'AUC B-scan', '88.7 ± 0.8', 'Khong', 'Bang 4.18'],
 ['Nhom 14', 'Nhu tren, chi lan kham dau', 'AUC volume', '97.6 ± 1.0 (gop: 98.1 [94.9; 100])', 'Khong', 'Bang 4.18'],
 ['Nhom 14', 'Nhu tren, chi lan kham cuoi', 'AUC volume', '82.8 ± 1.2 (gop: 83.3 [74.4; 91.8])', 'Khong', 'Bang 4.18'],
 ['Nhom 14', 'MLP BCVA + CST; MLP 16 biomarker (5 fold theo benh nhan)', 'bAcc', '76.6; 67.2', 'Gan', 'Bang 4.16, 4.20'],
 ['Nhom 14', 'Logistic BCVA + CST (duong co so sieu du lieu)', 'AUC [CI 95%]', '0.860 [0.808; 0.908]; lan dau 0.986; lan cuoi 0.776', '—', 'Bang 4.16'],
 ['Nhom 14', 'Logistic BCVA + CST + biomarker', 'AUC [CI 95%]', '0.893 [0.853; 0.935]', '—', 'Bang 4.16'],
 ['MIRAGE [9]', 'Theo benh nhan; B-scan trung tam; linear probe', 'AUROC', 'Lan dau 98.8 (RETFound); lan cuoi 94.0 (RETFound), 80.2 (MIRAGE)', 'Khong', 'Bang 4.20'],
 ['VLFAT [8]', 'Volume, moi lan kham; theo benh nhan; 80/10/10', 'bAcc / AUROC', 'VLFAT 0.95/0.97; ViT/FAT 0.95/0.99; FE ViViT 0.93/0.98; ResNet-18 gop TB 0.72/0.83', 'Khong', 'Bang 4.20'],
 ['EyeMoSt+ [10]', '8:1:1, khong noi chia theo benh nhan', 'Accuracy', '0.93 den 1.00 (nghi ro ri)', 'Khong', 'Bang 4.20'],
 ['Fowler va cs [7]', 'Theo mat 76/20; moi lan kham; hai phac do dieu tri khac nhau', 'Accuracy', '> 90% (muc B-scan)', 'Khong', 'Bang 4.20'],
]
add('so_sanh_olives_drdme_voi_bai_goc', 'OLIVES: phan loai DR/DME, nhom so voi bai goc va cac bai khac',
    'Giao thuc khac nhau (muc B-scan hay volume, chia theo mat hay benh nhan, co pretrain hay khong) nen chi dong "khong pretrain, 1 seed" gan voi bai goc. Chia theo mat lam AUC lac quan them khoang +0.9 diem [-1.0; +2.8] (Bang 4.19). Nhan DR/DME trung ten thu nghiem: hoi quy logistic BCVA + CST dat AUC 0.986 o lan kham dau (Bang 4.16).', hdr, rows)

hdr = ['bien', 'AUROC_chung_tb', 'sd_5_seed', 'trong_PRIME', 'trong_TREX', 'lan_dau', 'lan_cuoi',
       'anh_%', 'anh_ci95_thap', 'anh_ci95_cao', 'sieu_du_lieu_HGB_%', 'anh_tru_sieu_du_lieu', 'hieu_ci95_thap', 'hieu_ci95_cao',
       'xep_chong_%', 'xep_chong_tru_anh', 'xc_ci95_thap', 'xc_ci95_cao', 'OR_tho_TREX_vs_PRIME', 'OR_hieu_chinh', 'ban_ghi']
B = [
 ('DRT/ME', .967, .002, .936, .967, .969, .952, 97.2, 96.2, 98.0, 84.1, 13.1, 9.8, 16.9, 96.7, -0.50, -0.95, -0.14, '6.14 [3.83; 11.49]', '8.58 [4.77; 19.64]'),
 ('Fluid (IRF)', .951, .002, .913, .960, .959, .930, 95.6, 94.5, 96.5, 78.8, 16.9, 13.3, 20.5, 95.3, -0.34, -0.65, -0.00, '4.27 [2.74; 7.37]', '5.32 [3.33; 9.55]'),
 ('FAVF', .877, .006, .855, .886, .899, .857, 88.4, 84.6, 91.5, 54.8, 33.4, 25.5, 40.9, 88.0, -0.37, -3.12, 2.20, '1.74 [0.98; 3.81]', '1.74 [0.91; 4.05]'),
 ('IR HRF', .867, .004, .800, .907, .903, .813, 87.6, 85.1, 89.8, 64.8, 22.8, 18.8, 26.5, 86.5, -1.08, -1.80, -0.27, '1.67 [1.05; 2.63]', '1.73 [1.07; 2.74]'),
 ('PAVF', .826, .010, .797, .849, .821, .832, 83.6, 79.2, 87.5, 49.7, 33.5, 24.8, 41.9, 80.6, -2.98, -5.62, -0.57, '1.12 [0.62; 2.15]', '1.12 [0.59; 2.10]'),
]
rows = [[*b, 'Bang 4.21, 4.22, 4.23'] for b in B]
mm, ss = mean_sd([b[1] for b in B])
rows.append(['TB 5 biomarker', round(mm, 3), 0.003, '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', 'Bang 4.25 (0.897, SD mau 0.003)'])
if abs(mm - 0.897) > 0.001: BAD.append('biomarker mean')
add('so_sanh_olives_biomarker', 'OLIVES: AUROC 5 biomarker (ResNet-18 pretrain, ensemble 5 seed), so voi duong co so sieu du lieu',
    'AUROC chung = TB 5 seed (SD mau); cot anh_% va CI la ensemble, CI bootstrap theo benh nhan. Anh vuot sieu du lieu (HGB, cung fold) tu +13.1 den +33.5 diem; xep chong sieu du lieu khong giup them (am hoac chua 0). OR > 1: biomarker thuong gap hon o TREX.',
    hdr, rows)

hdr = ['bai', 'chia_tap', 'tien_xu_ly', 'ket_qua', 'so_thang_duoc', 'ban_ghi']
rows = [
 ['Kokilepersaud va cs [11]', 'Theo mat 76/20; test can bang 500/500 tu 20 mat; encoder dong bang', 'Random resized crop 224, lat, color jitter; ResNet-50', '5 biomarker: AUROC 0.676 den 0.819 tuy phuong phap', 'Khong', 'Bang 4.25'],
 ['VIP Cup giai nhat, Shahgir va cs [12]', '5-fold CV; test cua cuoc thi', '384-512 px; mean 0.1706, std 0.2112; AdamW 3e-5', '6 biomarker: F1 macro 0.724 (val, ensemble); 0.814 va 0.8527 (test 1, 2)', 'Khong (F1 macro)', 'Bang 4.25'],
 ['Nhom 14', '5 fold theo benh nhan', '224x224; (x/255 - 0.449)/0.226; ResNet-18 pretrain, 8 epoch', 'AUROC TB 5 biomarker 0.897 (5 seed, SD mau 0.003)', 'Khong (giao thuc khac)', 'Bang 4.25'],
]
add('so_sanh_olives_biomarker_voi_bai_khac', 'OLIVES biomarker: nhom so voi cac bai khac (tien xu ly va do do)', 'Khong so thang duoc vi giao thuc va do do khac nhau.', hdr, rows)

# ---------------------------------------------------------------- Do nhay + chi phi (Bang 4.33, 4.34)
hdr = ['yeu_to', 'thay_doi', 'tac_dong', 'nguon']
rows = [
 ['Chuan hoa dau vao (ImageNet augreg2)', 'mean/std ImageNet -> 0.5', '+1.94 diem (p = 0.09, n = 3); hoi tu tot hon', 'Muc 4.2.2'],
 ['Tang cuong do sang ±10%', 'co -> khong', '<= 0.3 diem, khong co y nghia', 'Muc 4.2.2'],
 ['Seed', '5 seed', 'SD 1.30 (ImageNet), 0.57 (MAE); min-max 3.2 diem o ImageNet', 'Bang 4.3'],
 ['Chay lai cung seed (GPU khong tat dinh)', '2 lan chay MAE', '<= 0.04 diem (3D tai lap den chu so thu tu)', 'Bang 4.6'],
 ['Ngan sach epoch (MAE)', '20 -> 50 epoch', '83.32 -> 83.25 (1 seed)', 'Bang 4.7'],
 ['Pretrain 3D', 'Kinetics -> ngau nhien', '-1.70 [-2.59; -0.86]', 'Bang 4.10'],
 ['Do chinh xac so', 'fp32 -> fp16 (3D)', '1.7e-5', 'Bang 4.33'],
 ['Nguong van hanh', 'Youden -> 0.5 (3D seed 0)', 'do nhay 90.4% -> 59.8%; do dac hieu 89.4% -> 97.7%', 'Muc 4.5'],
 ['Nguong theo nhom (3D seed 0)', 'Youden rieng tung nhom chung toc', 'bAcc 0.879 / 0.897 / 0.895 (Asian / Black / White) khong hon nguong chung 0.899', 'Muc 4.5'],
 ['Cach chia OLIVES', 'theo benh nhan -> theo mat', '+0.9 diem AUC [-1.0; +2.8] (lac quan)', 'Bang 4.19'],
 ['Chon epoch theo validation', 'AUC validation - test', '+4.1 (ImageNet 0.5), +0.6 (MAE)', 'Bang 4.1'],
]
add('so_sanh_do_nhay_ket_qua', 'Do nhay cua ket qua theo cac yeu to', 'Nguon: Bang 4.34 cua bao cao.', hdr, rows)
hdr = ['chi_tieu', 'r3d_18 (OCT 3D, 64x128x128, T4)', 'ViT-B/16 (SLO 224x224)']
rows = [['So tham so', '33.15 trieu (do)', 'khoang 86 trieu (theo [14]; chua do lai)'], ['GFLOPs moi benh nhan', '415.4 (do)', 'chua do'],
        ['Do tre fp32, batch 1 / batch 8 (ms/benh nhan)', '118.7-127.4 / 121.3-137.8', 'chua do'], ['Do tre fp16, batch 1 / batch 8 (ms/benh nhan)', '30.0-32.7 / 27.6-30.4', 'chua do'],
        ['Chenh AUC fp16 so voi fp32 (seed 0)', '1.7e-5', 'chua do'], ['Dung luong checkpoint', 'khoang 133 MB', 'chua do'],
        ['Thoi gian huan luyen', '95-105 phut/seed (5 epoch)', '18.5 phut/seed (ImageNet), 21 phut/seed (MAE); 20 epoch'], ['Thoi gian huan luyen biomarker', '—', 'khoang 10.3 phut/seed (ResNet-18, 8 epoch)']]
add('so_sanh_chi_phi_tinh_toan', 'Chi phi tinh toan do duoc', 'Nguon: Bang 4.33 cua bao cao.', hdr, rows)

# ================================================================ ghi file
def write_csv(stem, header, rows):
    with open(os.path.join(OUT, stem + '.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)

def md_table(header, rows):
    esc = lambda x: str(x).replace('|', '/')
    s = '| ' + ' | '.join(header) + ' |\n|' + '---|' * len(header) + '\n'
    return s + ''.join('| ' + ' | '.join(esc(c) for c in r) + ' |\n' for r in rows)

for stem, title, note, header, rows in TABLES:
    write_csv(stem, header, rows)

with open(os.path.join(OUT, 'BANG_SO_SANH.md'), 'w', encoding='utf-8') as f:
    f.write('# Bang so sanh ket qua - Nhom 14, de tai 2.2\n\n')
    f.write('Tu dong sinh boi `results/build_comparison_tables.py` tu cac bang cua bao cao. TB ± SD o cac bang co AUC tung seed duoc tinh lai (SD mau, ddof=1) va doi chieu voi bao cao.\n\n')
    for i, (stem, title, note, header, rows) in enumerate(TABLES, 1):
        f.write(f'## {i}. {title}\n\n{note}\n\n{md_table(header, rows)}\n_File CSV: `results/{stem}.csv`_\n\n')

try:
    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
    from openpyxl.utils import get_column_letter
    wb = Workbook(); wb.remove(wb.active)
    thin = Side(style='thin', color='999999'); bd = Border(left=thin, right=thin, top=thin, bottom=thin)
    for i, (stem, title, note, header, rows) in enumerate(TABLES, 1):
        ws = wb.create_sheet(f'{i:02d}_' + stem.replace('so_sanh_', '')[:24])
        ws.append([title]); ws.append([note]); ws.append([])
        ws.append(header)
        for c in ws[4]:
            c.font = Font(name='Arial', bold=True, color='FFFFFF', size=10); c.fill = PatternFill('solid', fgColor='1F4E78')
            c.alignment = Alignment(wrap_text=True, vertical='center', horizontal='center'); c.border = bd
        first = 5
        for r in rows: ws.append(r)
        # cong thuc chenh so voi bai goc (SLO, OCT): hieu = AUC nhom - dong dau (bai goc)
        if stem in ('so_sanh_slo_voi_bai_goc', 'so_sanh_oct3d_voi_bai_goc'):
            hi = header.index('hieu_so_voi_bai_goc_diem') + 1
            mi = header.index('auc_tb') + 1
            ml = get_column_letter(mi)
            for r in range(first + 1, first + len(rows)):
                if isinstance(ws.cell(r, hi).value, (int, float)):
                    ws.cell(r, hi).value = f'={ml}{r}-{ml}${first}'
        for r in ws.iter_rows(min_row=first, max_row=ws.max_row):
            for c in r:
                c.font = Font(name='Arial', size=10); c.alignment = Alignment(wrap_text=True, vertical='top'); c.border = bd
        ws['A1'].font = Font(name='Arial', bold=True, size=12); ws['A2'].font = Font(name='Arial', italic=True, size=9)
        for j, h in enumerate(header, 1):
            width = max([len(str(h))] + [len(str(rr[j - 1])) for rr in rows if j - 1 < len(rr)])
            ws.column_dimensions[get_column_letter(j)].width = min(max(10, width * 0.9), 48)
        ws.freeze_panes = 'B5'
    wb.save(os.path.join(OUT, 'bang_so_sanh_ket_qua.xlsx'))
except ImportError:
    print('Khong co openpyxl: bo qua file Excel')

print('\nTONG:', 'tat ca khop' if not BAD else f'{len(BAD)} muc lech: {BAD}')
sys.exit(1 if BAD else 0)
