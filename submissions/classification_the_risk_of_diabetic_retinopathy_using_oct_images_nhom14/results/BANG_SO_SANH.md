# Bang so sanh ket qua - Nhom 14, de tai 2.2

Tu dong sinh boi `results/build_comparison_tables.py` tu cac bang cua bao cao. TB ± SD o cac bang co AUC tung seed duoc tinh lai (SD mau, ddof=1) va doi chieu voi bao cao.

## 1. So sanh SLO 2D (ViT-B) voi bai goc, AUC test (%)

Hieu = AUC nhom - 85.22 (bai goc). Am = nhom thap hon bai goc. Bai goc dung 50 epoch, khong chuan hoa ImageNet, khong tang cuong; nhom dung 20 epoch (BC Muc 4.2.4). TB +/- SD tinh lai tu AUC tung seed (SD mau).

| nguon | mo_hinh_giao_thuc | n_seed | auc_tb | auc_sd | auc_tb_cong_tru_sd | ci95_t_thap | ci95_t_cao | hieu_so_voi_bai_goc_diem | ap_tb | ap_sd | epoch_tot_nhat_tb | auc_validation | so_thang_duoc | ghi_chu | ban_ghi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Bai goc [1] (Luo va cs, 2024) | ViT-B ImageNet co giam sat, 50 epoch, khong chuan hoa ImageNet, khong tang cuong |  | 85.22 | 0.21 | 85.22 ± 0.21 |  |  |  |  |  |  |  | Moc chinh | So lieu lay tu tep tong hop cua nhom, chua doi chieu toan van | Bang 4.8 |
| Nhom 14 - ImageNet norm 0.5, co TC | ViT-B ImageNet-21k->1k, 20 epoch, chuan hoa 0.5, co tang cuong do sang (cau hinh chinh) | 5 | 82.61 | 1.3 | 82.61 ± 1.30 | 81.0 | 84.23 | -2.61 | 39.51 | 1.72 | 4.6 | 86.7 | Co |  | Bang 4.3, 4.4, 4.8 |
| Nhom 14 - ImageNet norm 0.5, khong TC | Nhu tren, khong tang cuong | 5 | 82.91 | 1.27 | 82.91 ± 1.27 | 81.34 | 84.49 | -2.31 | 40.38 | 1.87 | 3.4 | 86.63 | Co |  | Bang 4.3, 4.4, 4.8 |
| Nhom 14 - MAE, co TC | ViT-B MAE, 20 epoch, co tang cuong | 5 | 83.1 | 0.57 | 83.10 ± 0.57 | 82.39 | 83.81 | -2.12 | 44.2 | 0.95 | 8.8 | 83.67 | Co |  | Bang 4.3, 4.4, 4.8 |
| Nhom 14 - MAE, khong TC | ViT-B MAE, 20 epoch, khong tang cuong | 3 | 83.38 | 0.26 | 83.38 ± 0.26 | 82.72 | 84.03 | -1.84 | 44.07 | 0.76 | 8.0 | 83.59 | Co |  | Bang 4.3, 4.4, 4.8 |
| Nhom 14 - ImageNet norm sai, co TC | Chuan hoa mean/std ImageNet (khong khop trong so augreg2); cau hinh da bi loai | 3 | 80.93 | 0.82 | 80.93 ± 0.82 | 78.89 | 82.96 | -4.29 | 34.83 | 1.17 | 3.3 | 82.32 | Co | Cau hinh da bi loai | Bang 4.3, 4.4, 4.8 |
| Nhom 14 - ImageNet norm sai, khong TC | Nhu tren, khong tang cuong | 3 | 80.89 | 0.88 | 80.89 ± 0.88 | 78.7 | 83.07 | -4.33 | 34.44 | 1.84 | 2.3 | 82.2 | Co | Cau hinh da bi loai | Bang 4.3, 4.4, 4.8 |
| FAS [3] (Shi va cs, TVST 2025) | EfficientNet tren SLO (phu luc cua bai): 79 -> 81 khi them FAS |  |  |  | 79 -> 81 |  |  |  |  |  |  |  | Khong | Mo hinh va cach chia khac | Bang 4.8 |
| RED-Sphere [4] (2026) | Chi huan luyen tren nhom White, kiem tra Asian va Black, lr 1e-6 |  |  |  | 55.54 -> 59.47 (TB 10 backbone) |  |  |  |  |  |  |  | Khong | Bao cao tu danh dau can doi chieu tieu de/tac gia | Bang 4.8 |
| OcularBench [5] (2026) | Chia lai 70/15/15 theo benh nhan |  |  |  | chi bao cao accuracy, khong co AUC |  |  |  |  |  |  |  | Khong |  | Bang 4.8 |

_File CSV: `results/so_sanh_slo_voi_bai_goc.csv`_

## 2. So sanh OCT 3D voi bai goc, AUC test (%)

Hieu = AUC nhom - 92.22 (bai goc). Bai goc chon epoch theo test nen co the lac quan; nhom chon theo validation, dung pretrain Kinetics (tru dong khong pretrain), dau vao 64x128x128 (BC Muc 4.2.5, Bang 4.26). SD mau tu 3 seed.

| nguon | mo_hinh_giao_thuc | n_seed | seed0 | seed1 | seed2 | auc_tb | auc_sd | auc_tb_cong_tru_sd | hieu_so_voi_bai_goc_diem | so_thang_duoc | ghi_chu | ban_ghi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Bai goc [1] | ResNet-18 kieu CIFAR -> 3D, khong pretrain, 50 epoch, chon epoch theo test |  |  |  |  | 92.22 | 0.53 | 92.22 ± 0.53 |  | Moc chinh | Co the lac quan vi chon epoch theo test | Bang 4.9, 4.11 |
| Eye Fairness [2] (ban nop ICLR) | Nhu tren + FIS; 10 epoch, lr 1e-4 |  |  |  |  | 93.27 |  | 93.27 (chung toc); 93.58 (thuoc tinh khac) |  | Gan bai | Ban nop hoi nghi | Bang 4.11 |
| FAS [3] ResNet-18 3D | Truoc -> sau FAS |  |  |  |  |  |  | 87.6 -> 88.9 (ES-AUC chung toc 80.5 -> 85.2) |  | Khong | FairVision30k, giao thuc khac | Bang 4.11 |
| FAS [3] DenseNet-121 3D | Truoc -> sau FAS |  |  |  |  |  |  | 91.4 -> 92.4 (ES-AUC 81.2 -> 86.7) |  | Khong | FairVision30k, giao thuc khac | Bang 4.11 |
| Nhom 14 - r3d_18 Kinetics (baseline) | r3d_18, 5 epoch, bs 8, lr 1e-4, AMP, dau vao 64x128x128 | 3 | 95.16 | 94.72 | 95.07 | 94.98 | 0.23 | 94.98 ± 0.23 | 2.76 | Mot phan | Chon epoch theo validation; pretrain Kinetics khac bai | Bang 4.9, 4.11 |
| Nhom 14 - r3d_18 Kinetics + FIS (c=0.5) | r3d_18, 5 epoch, bs 8, lr 1e-4, AMP, dau vao 64x128x128 | 3 | 95.43 | 95.12 | 95.51 | 95.35 | 0.21 | 95.35 ± 0.21 | 3.13 | Mot phan | Cach dien giai FIS cua nhom | Bang 4.9, 4.11 |
| Nhom 14 - r3d_18 khong pretrain | r3d_18, 5 epoch, bs 8, lr 1e-4, AMP, dau vao 64x128x128 | 3 | 93.51 | 93.1 | 93.24 | 93.28 | 0.21 | 93.28 ± 0.21 | 1.06 | Gan nhat | Gan bai nhat ve giao thuc (khong pretrain); 5 epoch, 3 seed | Bang 4.9, 4.11 |

_File CSV: `results/so_sanh_oct3d_voi_bai_goc.csv`_

## 3. Tac dong cua Fair Identity Scaling (OCT 3D, thuoc tinh chung toc): nhom so voi bai goc

Hieu theo seed va CI 95% bootstrap (1.000 lan) theo 3 seed ghep cap. Chi AUC nhom Black co CI khong chua 0; moi chi so cong bang tong hop (ES-AUC, PSD) co CI chua 0, nen khong ket luan co y nghia thong ke (BC Muc 4.2.6).

| chi_so_test | bai_goc_truoc_FIS | bai_goc_sau_FIS | bai_goc_hieu | nhom_baseline_tb_sd | nhom_FIS_tb_sd | nhom_hieu_theo_seed_0_1_2 | nhom_hieu_tb | nhom_ci95_thap | nhom_ci95_cao | ci_chua_0 | cung_chieu_voi_bai | ban_ghi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AUC tong |  |  |  | 94.98 ± 0.23 | 95.35 ± 0.21 | +0.28; +0.39; +0.44 | 0.37 | -0.03 | 0.79 | Co |  | Bang 4.12 |
| ES-AUC chung toc | 81.97 | 85.78 | 3.81 | 87.61 ± 0.77 | 89.62 ± 0.56 | +3.09; +0.73; +2.22 | 2.01 | -0.47 | 3.76 | Co | Co | Bang 4.12, 4.14 |
| Mean PSD chung toc (%) | 5.07 | 3.46 | -1.61 | 3.54 ± 0.46 | 2.52 ± 0.22 | -1.88; -0.29; -0.87 | -1.01 | -1.79 | 0.04 | Co | Co | Bang 4.12, 4.14 |
| Max PSD chung toc (%) |  |  |  | 7.54 | 5.91 | -3.33; -0.24; -1.33 | -1.63 | -3.84 | 0.08 | Co |  | Bang 4.12 |
| AUC nhom Black | 85.13 | 87.29 | 2.16 | 89.2 | 91.0 | +2.82; +1.17; +1.42 | 1.81 | 0.62 | 3.33 | Khong | Co | Bang 4.12, 4.14 |
| AUC nhom White | 93.91 | 94.81 | 0.9 | 96.3 | 96.3 | -0.20; +0.08; +0.24 | 0.04 | -0.36 | 0.41 | Co | Gan nhu khong doi | Bang 4.12, 4.14 |
| AUC nhom Asian (16 duong) | 95.94 | 94.7 | -1.24 | 96.3 | 95.5 | -2.51; +1.05; -1.12 | -0.86 | -2.59 | 0.17 | Co | Co (nhieu, 16 duong) | Bang 4.12, 4.14 |
| ES-AUC gioi (khong nham toi) |  |  |  |  |  | +0.08; +0.80; +0.43 | 0.44 | -0.31 | 1.33 | Co |  | Bang 4.12 |
| ES-AUC dan toc (khong nham toi) |  |  |  |  |  | +0.94; +0.90; +1.56 | 1.13 | -0.41 | 3.13 | Co |  | Bang 4.12 |

_File CSV: `results/so_sanh_FIS_nhom_va_bai_goc.csv`_

## 4. Ablation SLO: hieu AUC ghep cap theo seed (diem %)

CI 95% theo phan phoi t; p Holm hieu chinh da so sanh. Voi n = 3 cac kiem dinh co cong suat thap (BC Muc 4.2.2).

| so_sanh_A_tru_B | n_seed | hieu_tb_diem | ci95_thap | ci95_cao | p_t | p_wilcoxon | p_holm | ket_luan | ban_ghi |
|---|---|---|---|---|---|---|---|---|---|
| ImageNet 0.5 co TC - MAE co TC | 5 | -0.49 | -1.92 | 0.94 | 0.4 | 0.44 | 1.0 | Khong khac biet do duoc (ANOVA p = 0.14) | Bang 4.5, 4.7 |
| ImageNet 0.5 khong TC - MAE co TC | 5 | -0.19 | -1.24 | 0.86 | 0.64 | 0.63 | 1.0 | Khong khac biet | Bang 4.5 |
| ImageNet 0.5 khong TC - ImageNet 0.5 co TC | 5 | 0.3 | -0.68 | 1.27 | 0.44 | 0.81 | 1.0 | Tang cuong khong tac dong do duoc | Bang 4.5, 4.7 |
| MAE khong TC - MAE co TC | 3 | 0.01 | -0.16 | 0.17 | 0.91 |  | 1.0 | Tang cuong khong tac dong do duoc | Bang 4.5, 4.7 |
| ImageNet 0.5 co TC - ImageNet norm sai co TC | 3 | 1.64 | -2.24 | 5.52 | 0.21 |  | 1.0 | Huong nhat quan, chua du y nghia | Bang 4.5 |
| ImageNet 0.5 khong TC - ImageNet norm sai khong TC | 3 | 2.24 | -0.66 | 5.15 | 0.08 |  | 0.64 | Huong nhat quan, chua du y nghia | Bang 4.5 |
| Chuan hoa dau vao (norm 0.5 - norm sai), gop | 3 | 1.94 | -0.77 | 4.65 | 0.09 |  |  | 6/6 cap duong; DeLong seed 2: Holm 0.0125 va 0.021 | Bang 4.7 |
| Epoch (MAE seed 0): 50 epoch - 20 epoch | 1 | -0.07 |  |  |  |  |  | 83.25 so voi 83.32; khong cai thien | Bang 4.7 |

_File CSV: `results/so_sanh_ablation_slo.csv`_

## 5. DeLong ghep cap tren cung 3.000 mau test, SLO

Hieu AUC A - B (diem %). Chay lai MAE cung seed lech <= 0.04 diem: day la nhiem GPU khong tat dinh, can doc cac chenh lech khac voi nguong nay.

| so_sanh_A_tru_B | seed | hieu_diem | p_DeLong | p_Holm | ban_ghi |
|---|---|---|---|---|---|
| ImageNet 0.5 co TC - MAE co TC | 0 | -0.49 | 0.61 | 1.0 | Bang 4.6 |
|  | 1 | -2.02 | 0.081 | 0.73 | Bang 4.6 |
|  | 2 | 0.1 | 0.91 | 1.0 | Bang 4.6 |
| ImageNet 0.5 khong TC - MAE co TC | 0 | -0.52 | 0.59 | 1.0 | Bang 4.6 |
|  | 1 | -0.33 | 0.75 | 1.0 | Bang 4.6 |
|  | 2 | 0.13 | 0.88 | 1.0 | Bang 4.6 |
| ImageNet norm sai - norm 0.5 (co TC) | 0 | -1.43 | 0.19 | 1.0 | Bang 4.6 |
|  | 1 | -0.19 | 0.87 | 1.0 | Bang 4.6 |
|  | 2 | -3.29 | 0.001 | 0.0125 | Bang 4.6 |
| ImageNet norm sai - norm 0.5 (khong TC) | 0 | -0.91 | 0.33 | 1.0 | Bang 4.6 |
|  | 1 | -2.75 | 0.013 | 0.13 | Bang 4.6 |
|  | 2 | -3.08 | 0.002 | 0.021 | Bang 4.6 |
| MAE - MAE (chay lai, cung seed) | 0 | 0.04 | 0.56 |  | Bang 4.6 |
|  | 1 | 0.003 | 0.51 |  | Bang 4.6 |
|  | 2 | 0.002 | 0.55 |  | Bang 4.6 |

_File CSV: `results/so_sanh_delong_slo_theo_seed.csv`_

## 6. Cong bang SLO theo chung toc: AUC theo nhom va chi so tong hop (%; TB ± SD mau giua seed)

Asian chi 16 ca duong trong test nen AUC Asian rat nhieu. MAE co mean PSD thap hon (4.39 so voi 7.68); theo Bang 4.30-4.31, khac biet nam o AUC Asian (80.4 so voi 69.2), con Black va White khong khac biet.

| cau_hinh | asian_16_duong_tb | asian_sd | black_59_tb | black_sd | white_186_tb | white_sd | es_auc_chung_toc_tb | es_auc_sd | mean_psd_tb | mean_psd_sd | max_psd_tb | max_psd_sd | es_auc_gioi_tb | es_auc_gioi_sd | es_auc_dan_toc_tb | es_auc_dan_toc_sd | ban_ghi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ImageNet norm 0.5, co TC | 69.2 | 2.7 | 76.8 | 0.9 | 84.5 | 1.5 | 68.21 | 1.16 | 7.68 | 0.87 | 18.55 | 2.06 | 79.75 | 2.06 | 79.13 | 2.08 | Bang 4.30 |
| ImageNet norm 0.5, khong TC | 70.7 | 1.2 | 77.3 | 1.4 | 84.7 | 1.7 | 69.38 | 1.1 | 6.98 | 0.43 | 16.81 | 1.12 | 80.18 | 1.69 | 79.63 | 0.85 | Bang 4.30 |
| MAE, co TC | 80.4 | 2.6 | 76.0 | 0.6 | 84.5 | 0.8 | 74.65 | 1.7 | 4.39 | 0.49 | 10.16 | 1.39 | 81.86 | 0.39 | 78.87 | 1.58 | Bang 4.30 |
| MAE, khong TC | 78.8 | 1.8 | 76.0 | 0.6 | 84.9 | 0.6 | 73.42 | 0.72 | 4.6 | 0.26 | 10.77 | 1.27 | 81.82 | 0.45 | 79.84 | 0.96 | Bang 4.30 |
| ImageNet norm sai, co TC | 69.0 | 0.9 | 76.2 | 0.8 | 82.3 | 1.0 | 68.55 | 0.46 | 6.72 | 0.89 | 16.43 | 2.15 | 80.1 | 0.88 | 76.97 | 1.76 | Bang 4.30 |

_File CSV: `results/so_sanh_cong_bang_slo_chung_toc.csv`_

## 7. DeLong ghep cap theo tung nhom chung toc: ImageNet norm 0.5 co TC - MAE co TC (hieu AUC, diem %)

p chua hieu chinh da so sanh. Nhom Asian: ImageNet thap hon MAE o ca 5/5 seed (4/5 seed p < 0.05 chua hieu chinh); Black va White khong khac biet.

| seed | asian_hieu_diem | asian_p | black_hieu_diem | black_p | white_hieu_diem | white_p | ban_ghi |
|---|---|---|---|---|---|---|---|
| 0 | -11.79 | 0.021 | 2.29 | 0.38 | -0.16 | 0.87 | Bang 4.31 |
| 1 | -10.56 | 0.012 | 1.57 | 0.57 | -2.4 | 0.075 | Bang 4.31 |
| 2 | -6.77 | 0.066 | -1.46 | 0.48 | 1.1 | 0.27 | Bang 4.31 |
| 3 | -15.47 | 0.007 | 1.16 | 0.67 | -0.28 | 0.84 | Bang 4.31 |
| 4 | -11.12 | 0.007 | 0.21 | 0.94 | 2.03 | 0.088 | Bang 4.31 |
| TB ± SD (tinh lai) | -11.14 ± 3.11 |  | 0.75 ± 1.45 |  | 0.06 ± 1.67 |  | tinh lai tu 5 seed |

_File CSV: `results/so_sanh_delong_slo_theo_chung_toc.csv`_

## 8. Cong bang tai nguong van hanh Youden chung (do nhay / do dac hieu, %)

SLO: TB cac seed. OCT 3D: tung lan chay. Tu baseline sang FIS, do nhay tang va do dac hieu giam o ca Black va White; chenh lech Black - White van con (Bang 4.13).

| cau_hinh | black_do_nhay | black_do_dac_hieu | white_do_nhay | white_do_dac_hieu | chenh_do_nhay_black_tru_white | chenh_do_dac_hieu_black_tru_white | ban_ghi |
|---|---|---|---|---|---|---|---|
| SLO ImageNet norm 0.5, co TC | 81.4 | 61.6 | 73.9 | 79.1 | 7.5 | -17.5 | Bang 4.32 |
| SLO ImageNet norm 0.5, khong TC | 82.0 | 59.9 | 76.3 | 76.7 | 5.7 | -16.8 | Bang 4.32 |
| SLO MAE, co TC | 74.6 | 62.8 | 69.4 | 80.7 | 5.2 | -17.9 | Bang 4.32 |
| SLO MAE, khong TC | 72.3 | 65.9 | 68.3 | 82.9 | 4.0 | -17.0 | Bang 4.32 |
| OCT 3D baseline, seed 1 | 76 | 89 | 82 | 95 | -6 | -6 | Bang 4.13 |
| OCT 3D baseline, seed 2 | 81 | 85 | 88 | 93 | -7 | -8 | Bang 4.13 |
| OCT 3D FIS, seed 0 | 85 | 81 | 92 | 90 | -7 | -9 | Bang 4.13 |
| OCT 3D FIS, seed 1 | 85 | 79 | 93 | 89 | -8 | -10 | Bang 4.13 |
| OCT 3D FIS, seed 2 | 88 | 77 | 93 | 87 | -5 | -10 | Bang 4.13 |

_File CSV: `results/so_sanh_cong_bang_nguong_van_hanh.csv`_

## 9. Chi so tai nguong Youden, SLO ViT-B ImageNet norm 0.5 co TC (test, %)

Nguong Youden chon tren validation roi ap len test (%); PPV thap (~20-25%) la he qua cua ty le duong ~8.7% (261/3.000).

| seed | nguong | do_nhay | do_dac_hieu | bAcc | PPV | NPV | ban_ghi |
|---|---|---|---|---|---|---|---|
| 0 | 0.025 | 79.3 | 72.8 | 76.0 | 21.7 | 97.4 | Bang 4.27/4.28 |
| 1 | 0.045 | 70.1 | 77.5 | 73.8 | 22.9 | 96.5 | Bang 4.27/4.28 |
| 2 | 0.009 | 82.0 | 70.1 | 76.0 | 20.7 | 97.6 | Bang 4.27/4.28 |
| 3 | 0.006 | 70.1 | 78.4 | 74.3 | 23.6 | 96.5 | Bang 4.27/4.28 |
| 4 | 0.063 | 73.6 | 78.9 | 76.2 | 25.0 | 96.9 | Bang 4.27/4.28 |
| TB (tinh lai) | 0.03 | 75.0 | 75.5 | 75.3 | 22.8 | 97.0 | khop TB bao cao in |
| SD mau (tinh lai) | 0.024 | 5.4 | 3.9 | 1.1 | 1.7 | 0.5 | ddof=1 |
| TB ± SD | 0.030 ± 0.024 | 75.0 ± 5.4 | 75.5 ± 3.9 | 75.3 ± 1.1 | 22.8 ± 1.7 | 97.0 ± 0.5 |  |

_File CSV: `results/so_sanh_nguong_youden_slo_imagenet.csv`_

## 10. Chi so tai nguong Youden, SLO ViT-B MAE co TC (test, %)

Nguong Youden chon tren validation roi ap len test (%); PPV thap (~20-25%) la he qua cua ty le duong ~8.7% (261/3.000).

| seed | nguong | do_nhay | do_dac_hieu | bAcc | PPV | NPV | ban_ghi |
|---|---|---|---|---|---|---|---|
| 0 | 0.089 | 67.8 | 80.6 | 74.2 | 25.0 | 96.3 | Bang 4.27/4.28 |
| 1 | 0.068 | 68.6 | 80.0 | 74.3 | 24.6 | 96.4 | Bang 4.27/4.28 |
| 2 | 0.078 | 67.8 | 80.9 | 74.3 | 25.2 | 96.3 | Bang 4.27/4.28 |
| 3 | 0.013 | 74.7 | 71.4 | 73.1 | 20.0 | 96.7 | Bang 4.27/4.28 |
| 4 | 0.048 | 75.9 | 72.6 | 74.2 | 20.9 | 96.9 | Bang 4.27/4.28 |
| TB (tinh lai) | 0.059 | 71.0 | 77.1 | 74.0 | 23.1 | 96.5 | khop TB bao cao in |
| SD mau (tinh lai) | 0.03 | 4.0 | 4.7 | 0.5 | 2.5 | 0.3 | ddof=1 |
| TB ± SD | 0.059 ± 0.030 | 71.0 ± 4.0 | 77.1 ± 4.7 | 74.0 ± 0.5 | 23.1 ± 2.5 | 96.5 ± 0.3 |  |

_File CSV: `results/so_sanh_nguong_youden_slo_mae.csv`_

## 11. Hieu chuan xac suat SLO truoc/sau Platt scaling (TB 3 seed, seed 0-2)

Platt hoc tren validation. ECE giam ro nhung kiem dinh Hosmer-Lemeshow van co y nghia (p < 0.05) o ca 4 cau hinh, nen chua coi la hieu chuan tot; MAE co Brier tho tot nhat (0.0653). Chua co calibration slope/intercept.

| cau_hinh | brier_tho | ece_tho | brier_platt | ece_platt | ece_giam_% | HL_p_platt | ban_ghi |
|---|---|---|---|---|---|---|---|
| ImageNet norm sai, co TC | 0.0704 | 0.037 | 0.068 | 0.013 | 64.9 | 0.035 | Bang 4.29 |
| ImageNet norm 0.5, co TC | 0.0719 | 0.05 | 0.0666 | 0.018 | 64.0 | 0.001 | Bang 4.29 |
| ImageNet norm 0.5, khong TC | 0.068 | 0.043 | 0.0656 | 0.017 | 60.5 | 0.002 | Bang 4.29 |
| MAE, co TC | 0.0653 | 0.032 | 0.0627 | 0.014 | 56.2 | 0.022 | Bang 4.29 |

_File CSV: `results/so_sanh_hieu_chuan_slo.csv`_

## 12. Hop nhat muon SLO + OCT 3D: AUC test (%)

p la DeLong ghep cap voi 3D mot minh. Muc tang trung binh chi +0.14 den +0.34 diem (p DeLong tung seed nho nhung muc tang nho). Xep chong tot nhat tren FIS: 95.64 ± 0.16.

| 3D | seed | auc_3d_mot_minh | w_chon_tren_val | auc_trung_binh_trong_so | tang_so_voi_3d | p_delong_tb_trong_so | auc_xep_chong | tang_so_voi_3d_2 | p_delong_xep_chong | ban_ghi |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 0 | 95.16 | 0.15 | 95.56 | 0.4 | 0.001 | 95.55 | 0.39 | <0.001 | Bang 4.15 |
| baseline | 1 | 94.72 | 0.05 | 94.88 | 0.16 | <0.001 | 95.06 | 0.34 | 0.002 | Bang 4.15 |
| baseline | 2 | 95.07 | 0.05 | 95.21 | 0.14 | <0.001 | 95.37 | 0.3 | 0.001 | Bang 4.15 |
| baseline - TB ± SD |  | 94.98 ± 0.23 |  | 95.22 ± 0.34 | +0.23 |  | 95.33 ± 0.25 | +0.34 |  | tinh lai tu 3 seed |
| FIS c=0.5 | 0 | 95.43 | 0.0 | 95.43 | 0.0 | — | 95.66 | 0.23 | <0.001 | Bang 4.15 |
| FIS c=0.5 | 1 | 95.12 | 0.1 | 95.42 | 0.3 | <0.001 | 95.47 | 0.35 | <0.001 | Bang 4.15 |
| FIS c=0.5 | 2 | 95.51 | 0.05 | 95.64 | 0.13 | <0.001 | 95.78 | 0.27 | 0.007 | Bang 4.15 |
| FIS c=0.5 - TB ± SD |  | 95.35 ± 0.21 |  | 95.50 ± 0.12 | +0.14 |  | 95.64 ± 0.16 | +0.28 |  | tinh lai tu 3 seed |

_File CSV: `results/so_sanh_hop_nhat_slo_oct.csv`_

## 13. OLIVES: phan loai DR/DME, nhom so voi bai goc va cac bai khac

Giao thuc khac nhau (muc B-scan hay volume, chia theo mat hay benh nhan, co pretrain hay khong) nen chi dong "khong pretrain, 1 seed" gan voi bai goc. Chia theo mat lam AUC lac quan them khoang +0.9 diem [-1.0; +2.8] (Bang 4.19). Nhan DR/DME trung ten thu nghiem: hoi quy logistic BCVA + CST dat AUC 0.986 o lan kham dau (Bang 4.16).

| nguon | giao_thuc | chi_so | ket_qua | so_thang_duoc | ban_ghi |
|---|---|---|---|---|---|
| OLIVES [6] (bai goc) | B-scan lan dau va cuoi; chia theo mat, test 20 mat; ResNet-18 khong pretrain; muc B-scan | bAcc | 70.15 ± 4.69 | Moc | Bang 4.20 |
| OLIVES [6] | MLP tren BCVA + CST | bAcc | 75.49 ± 1.98 | Moc | Bang 4.20 |
| OLIVES [6] | MLP tren biomarker | bAcc | 79.87 ± 3.03 | Moc | Bang 4.20 |
| OLIVES [6] | OCT + biomarker | bAcc | 82.33 ± 3.59 | Moc | Bang 4.20 |
| Nhom 14 | 5 fold theo benh nhan; ResNet-18 khong pretrain; muc volume; 1 seed | bAcc / AUC | 67.7 / 79.0 (nam trong ±1 SD cua bai) | Gan (khac muc va cach chia) | Bang 4.18, 4.20 |
| Nhom 14 | ResNet-18 pretrain ImageNet; tat ca lan kham; 5 seed; muc volume | bAcc | 82.8 ± 1.7 | Khong (pretrain, theo benh nhan) | Bang 4.18 |
| Nhom 14 | Nhu tren | AUC volume | 90.55 ± 0.95 (gop 5 seed: 91.0 [86.0; 95.5]) | Khong | Bang 4.18 |
| Nhom 14 | Nhu tren | AUC B-scan | 88.7 ± 0.8 | Khong | Bang 4.18 |
| Nhom 14 | Nhu tren, chi lan kham dau | AUC volume | 97.6 ± 1.0 (gop: 98.1 [94.9; 100]) | Khong | Bang 4.18 |
| Nhom 14 | Nhu tren, chi lan kham cuoi | AUC volume | 82.8 ± 1.2 (gop: 83.3 [74.4; 91.8]) | Khong | Bang 4.18 |
| Nhom 14 | MLP BCVA + CST; MLP 16 biomarker (5 fold theo benh nhan) | bAcc | 76.6; 67.2 | Gan | Bang 4.16, 4.20 |
| Nhom 14 | Logistic BCVA + CST (duong co so sieu du lieu) | AUC [CI 95%] | 0.860 [0.808; 0.908]; lan dau 0.986; lan cuoi 0.776 | — | Bang 4.16 |
| Nhom 14 | Logistic BCVA + CST + biomarker | AUC [CI 95%] | 0.893 [0.853; 0.935] | — | Bang 4.16 |
| MIRAGE [9] | Theo benh nhan; B-scan trung tam; linear probe | AUROC | Lan dau 98.8 (RETFound); lan cuoi 94.0 (RETFound), 80.2 (MIRAGE) | Khong | Bang 4.20 |
| VLFAT [8] | Volume, moi lan kham; theo benh nhan; 80/10/10 | bAcc / AUROC | VLFAT 0.95/0.97; ViT/FAT 0.95/0.99; FE ViViT 0.93/0.98; ResNet-18 gop TB 0.72/0.83 | Khong | Bang 4.20 |
| EyeMoSt+ [10] | 8:1:1, khong noi chia theo benh nhan | Accuracy | 0.93 den 1.00 (nghi ro ri) | Khong | Bang 4.20 |
| Fowler va cs [7] | Theo mat 76/20; moi lan kham; hai phac do dieu tri khac nhau | Accuracy | > 90% (muc B-scan) | Khong | Bang 4.20 |

_File CSV: `results/so_sanh_olives_drdme_voi_bai_goc.csv`_

## 14. OLIVES: AUROC 5 biomarker (ResNet-18 pretrain, ensemble 5 seed), so voi duong co so sieu du lieu

AUROC chung = TB 5 seed (SD mau); cot anh_% va CI la ensemble, CI bootstrap theo benh nhan. Anh vuot sieu du lieu (HGB, cung fold) tu +13.1 den +33.5 diem; xep chong sieu du lieu khong giup them (am hoac chua 0). OR > 1: biomarker thuong gap hon o TREX.

| bien | AUROC_chung_tb | sd_5_seed | trong_PRIME | trong_TREX | lan_dau | lan_cuoi | anh_% | anh_ci95_thap | anh_ci95_cao | sieu_du_lieu_HGB_% | anh_tru_sieu_du_lieu | hieu_ci95_thap | hieu_ci95_cao | xep_chong_% | xep_chong_tru_anh | xc_ci95_thap | xc_ci95_cao | OR_tho_TREX_vs_PRIME | OR_hieu_chinh | ban_ghi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DRT/ME | 0.967 | 0.002 | 0.936 | 0.967 | 0.969 | 0.952 | 97.2 | 96.2 | 98.0 | 84.1 | 13.1 | 9.8 | 16.9 | 96.7 | -0.5 | -0.95 | -0.14 | 6.14 [3.83; 11.49] | 8.58 [4.77; 19.64] | Bang 4.21, 4.22, 4.23 |
| Fluid (IRF) | 0.951 | 0.002 | 0.913 | 0.96 | 0.959 | 0.93 | 95.6 | 94.5 | 96.5 | 78.8 | 16.9 | 13.3 | 20.5 | 95.3 | -0.34 | -0.65 | -0.0 | 4.27 [2.74; 7.37] | 5.32 [3.33; 9.55] | Bang 4.21, 4.22, 4.23 |
| FAVF | 0.877 | 0.006 | 0.855 | 0.886 | 0.899 | 0.857 | 88.4 | 84.6 | 91.5 | 54.8 | 33.4 | 25.5 | 40.9 | 88.0 | -0.37 | -3.12 | 2.2 | 1.74 [0.98; 3.81] | 1.74 [0.91; 4.05] | Bang 4.21, 4.22, 4.23 |
| IR HRF | 0.867 | 0.004 | 0.8 | 0.907 | 0.903 | 0.813 | 87.6 | 85.1 | 89.8 | 64.8 | 22.8 | 18.8 | 26.5 | 86.5 | -1.08 | -1.8 | -0.27 | 1.67 [1.05; 2.63] | 1.73 [1.07; 2.74] | Bang 4.21, 4.22, 4.23 |
| PAVF | 0.826 | 0.01 | 0.797 | 0.849 | 0.821 | 0.832 | 83.6 | 79.2 | 87.5 | 49.7 | 33.5 | 24.8 | 41.9 | 80.6 | -2.98 | -5.62 | -0.57 | 1.12 [0.62; 2.15] | 1.12 [0.59; 2.10] | Bang 4.21, 4.22, 4.23 |
| TB 5 biomarker | 0.898 | 0.003 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | Bang 4.25 (0.897, SD mau 0.003) |

_File CSV: `results/so_sanh_olives_biomarker.csv`_

## 15. OLIVES biomarker: nhom so voi cac bai khac (tien xu ly va do do)

Khong so thang duoc vi giao thuc va do do khac nhau.

| bai | chia_tap | tien_xu_ly | ket_qua | so_thang_duoc | ban_ghi |
|---|---|---|---|---|---|
| Kokilepersaud va cs [11] | Theo mat 76/20; test can bang 500/500 tu 20 mat; encoder dong bang | Random resized crop 224, lat, color jitter; ResNet-50 | 5 biomarker: AUROC 0.676 den 0.819 tuy phuong phap | Khong | Bang 4.25 |
| VIP Cup giai nhat, Shahgir va cs [12] | 5-fold CV; test cua cuoc thi | 384-512 px; mean 0.1706, std 0.2112; AdamW 3e-5 | 6 biomarker: F1 macro 0.724 (val, ensemble); 0.814 va 0.8527 (test 1, 2) | Khong (F1 macro) | Bang 4.25 |
| Nhom 14 | 5 fold theo benh nhan | 224x224; (x/255 - 0.449)/0.226; ResNet-18 pretrain, 8 epoch | AUROC TB 5 biomarker 0.897 (5 seed, SD mau 0.003) | Khong (giao thuc khac) | Bang 4.25 |

_File CSV: `results/so_sanh_olives_biomarker_voi_bai_khac.csv`_

## 16. Do nhay cua ket qua theo cac yeu to

Nguon: Bang 4.34 cua bao cao.

| yeu_to | thay_doi | tac_dong | nguon |
|---|---|---|---|
| Chuan hoa dau vao (ImageNet augreg2) | mean/std ImageNet -> 0.5 | +1.94 diem (p = 0.09, n = 3); hoi tu tot hon | Muc 4.2.2 |
| Tang cuong do sang ±10% | co -> khong | <= 0.3 diem, khong co y nghia | Muc 4.2.2 |
| Seed | 5 seed | SD 1.30 (ImageNet), 0.57 (MAE); min-max 3.2 diem o ImageNet | Bang 4.3 |
| Chay lai cung seed (GPU khong tat dinh) | 2 lan chay MAE | <= 0.04 diem (3D tai lap den chu so thu tu) | Bang 4.6 |
| Ngan sach epoch (MAE) | 20 -> 50 epoch | 83.32 -> 83.25 (1 seed) | Bang 4.7 |
| Pretrain 3D | Kinetics -> ngau nhien | -1.70 [-2.59; -0.86] | Bang 4.10 |
| Do chinh xac so | fp32 -> fp16 (3D) | 1.7e-5 | Bang 4.33 |
| Nguong van hanh | Youden -> 0.5 (3D seed 0) | do nhay 90.4% -> 59.8%; do dac hieu 89.4% -> 97.7% | Muc 4.5 |
| Nguong theo nhom (3D seed 0) | Youden rieng tung nhom chung toc | bAcc 0.879 / 0.897 / 0.895 (Asian / Black / White) khong hon nguong chung 0.899 | Muc 4.5 |
| Cach chia OLIVES | theo benh nhan -> theo mat | +0.9 diem AUC [-1.0; +2.8] (lac quan) | Bang 4.19 |
| Chon epoch theo validation | AUC validation - test | +4.1 (ImageNet 0.5), +0.6 (MAE) | Bang 4.1 |

_File CSV: `results/so_sanh_do_nhay_ket_qua.csv`_

## 17. Chi phi tinh toan do duoc

Nguon: Bang 4.33 cua bao cao.

| chi_tieu | r3d_18 (OCT 3D, 64x128x128, T4) | ViT-B/16 (SLO 224x224) |
|---|---|---|
| So tham so | 33.15 trieu (do) | khoang 86 trieu (theo [14]; chua do lai) |
| GFLOPs moi benh nhan | 415.4 (do) | chua do |
| Do tre fp32, batch 1 / batch 8 (ms/benh nhan) | 118.7-127.4 / 121.3-137.8 | chua do |
| Do tre fp16, batch 1 / batch 8 (ms/benh nhan) | 30.0-32.7 / 27.6-30.4 | chua do |
| Chenh AUC fp16 so voi fp32 (seed 0) | 1.7e-5 | chua do |
| Dung luong checkpoint | khoang 133 MB | chua do |
| Thoi gian huan luyen | 95-105 phut/seed (5 epoch) | 18.5 phut/seed (ImageNet), 21 phut/seed (MAE); 20 epoch |
| Thoi gian huan luyen biomarker | — | khoang 10.3 phut/seed (ResNet-18, 8 epoch) |

_File CSV: `results/so_sanh_chi_phi_tinh_toan.csv`_

