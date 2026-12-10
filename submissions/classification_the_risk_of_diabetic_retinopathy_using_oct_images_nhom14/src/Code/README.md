# code_dr: mã chính của đồ án DR (SLO ViT-B, OCT 3D, FIS, OLIVES)

Gói này gom **mã chính** để đưa lên Drive. Nguyên tắc: không cần nhớ notebook nào chạy cái gì; mọi lần chạy đã nộp đều dựng lại được từ
(1) mã nền `oct_dr_pipeline_v7`, (2) hai bản vá, (3) `args.json` trong từng zip kết quả.

## 1. Cấu trúc
```
code_dr/
  README.md
  tools/
    apply_patches.py     áp --no_aug và --norm_half lên train.py/models.py (idempotent, dừng nếu mã khác bản đã xem)
    run_slo.py           chạy lại 6 cấu hình SLO (ViT-B) đúng tham số đã nộp
    snapshot_env.py      chụp nguyên mã đang chạy + MD5 + phiên bản thư viện/GPU -> code_snapshot.zip
    recover_commands.py  dựng lại lệnh train.py của MỌI lần chạy từ args.json trong results_*.zip
  kaggle_cells/          4 cell dán vào Kaggle (prepare, patch+snapshot, run, zip)
  analysis/              thống kê trên CPU, tính lại mọi số trong chương 4 từ results_*.zip
    common.py, 01_metrics_per_seed.py, 02_stats_tests.py, 03_figures.py, run_all.sh
  configs/commands.md    lệnh đã dựng lại từ args.json của 10 zip SLO
```

## 2. Phần KHÔNG có trong gói này và cách lấy (làm 1 lần, khoảng 30 phút)
Tôi chỉ có trong tay các zip kết quả SLO và các cell đã dán trong phiên làm việc. Các phần sau nằm trong notebook/Drive của bạn:

| Cần lấy | Nằm ở đâu | Cách lấy |
|---|---|---|
| Mã nền `oct_dr_pipeline_v7/proj/*.py` (train.py, models.py, data.py, utils.py, cache_fv.py, latency.py, tune_threshold.py, ...) | dataset Kaggle `fairvision-dr-cache` | Copy thư mục `oct_dr_pipeline_v7/proj` vào `code_dr/base_v7/`. Đây là mã quan trọng nhất; **chưa có trong gói** |
| Cell chạy 3D baseline / không pretrain / FIS | notebook `DiabeticsFV` (hoặc tên tương tự) | Mở **Version history** của notebook, mở từng bản đã commit, tải *Download code* (.ipynb/.py). Hoặc chạy `tools/recover_commands.py` trên các zip `results_r3d_*.zip` để có lệnh |
| Cell OLIVES (ResNet-18, biomarker, oof_preds) | notebook biomarker / Colab | Kaggle: Version history. Colab: **File → Revision history** |
| Cell cũ đã bị sửa | Kaggle Version history | Mỗi lần *Save & Run All* đều lưu nguyên mã của bản đó; mở bản cũ để xem |
| Tệp thống kê của 3D/OLIVES (DeLong 3D, hợp nhất, OR, bootstrap cụm) | Colab/Drive | Chưa có script trong gói; chép các cell Colab tương ứng vào `analysis/extra/` |

Lệnh nhanh để biết một lần chạy cũ dùng cờ gì (không cần notebook):
```
python tools/recover_commands.py <thư mục chứa results_*.zip> > configs/commands.md
```
Khóa `no_aug` / `norm_half` **không có** trong args.json nghĩa là lần chạy đó dùng train.py chưa vá (ví dụ hai lần ImageNet đầu, chuẩn hóa sai).

## 3. Dựng lại môi trường chạy SLO trên Kaggle
1. Upload thư mục `code_dr` thành dataset Kaggle (ví dụ `dr-code`); Input của notebook: `fairvision-dr-cache` + `dr-code`. GPU T4, Internet On.
2. Dán lần lượt `kaggle_cells/cell1` → `cell2` → `cell3` → `cell4` (mỗi tệp là một cell).
3. `cell2` chạy `apply_patches.py` rồi `snapshot_env.py`. Tải `code_snapshot.zip` ở tab Output: trong đó có mã đã vá, `MD5SUMS.txt`, `ENV.txt`, `pip_freeze_full.txt`. Đây là thứ còn thiếu của báo cáo (phiên bản thư viện).
4. `cell3`: đặt `SMOKE = False` rồi *Save & Run All*. Mỗi commit một cấu hình.

## 4. Các lần chạy SLO đã nộp
| Cấu hình (run_slo.py) | Zip | Seed | Cờ khác |
|---|---|---|---|
| IN_n05_aug | results_slo_aug_augreg2_in21k_ft_in1k_n05_e20_s012 / s34 | 0-2 / 3-4 | --norm_half |
| IN_n05_noaug | results_slo_noaug_augreg2_in21k_ft_in1k_n05_e20_s012 / s34 | 0-2 / 3-4 | --norm_half --no_aug |
| MAE_aug | results_slo_aug_mae_e20_s012 / s34 (+ s012_1 là lần chạy lại) | 0-2 / 3-4 | (chuẩn hóa ImageNet) |
| MAE_noaug | results_slo_noaug_mae_e20_s0 / s12 (nằm trong drive-download...zip) | 0 / 1-2 | --no_aug |
| IN_old_aug | results_slo_imagenet_e20_s0 / s12 | 0 / 1-2 | chuẩn hóa sai, train.py chưa vá |
| IN_old_noaug | results_slo_noaug_augreg2_in21k_ft_in1k_e20_s012 | 0-2 | --no_aug, chuẩn hóa sai |

Tham số chung (đối chiếu từng args.json): ViT-B/16 timm, 20 epoch, bs 64, lr 1,25e-4, layer_decay 0,55, drop_path 0,1, warmup 2, wd 0,01, AMP,
`--loss ce`, `--thr_strategy youden`, `--pool mean`.

## 5. Chạy lại phân tích (CPU)
```
cd analysis
sh run_all.sh <thư mục chứa các results_*.zip> out      # có thể chứa cả drive-download...zip (zip lồng nhau)
python 03_figures.py --results <thư mục zip> --out out
```
Đã kiểm tra trên các zip đã nộp: tái tạo đúng AUC từng cấu hình (ví dụ ImageNet norm 0,5 có TC: 82,61 ± 1,30), kiểm định t ghép cặp (p = 0,40), ANOVA (F = 2,77; p = 0,14), Holm 8 phép thử và bảng hiệu chuẩn.
Cần: python ≥ 3.9, numpy, scipy, scikit-learn, pandas, matplotlib.

## 6. Lưu ý khi đưa lên Drive
- **Không đưa**: `best.pt`, `last.pt`, cache dữ liệu (`*_x.npy`), dữ liệu FairVision/OLIVES (có giấy phép riêng), `kaggle.json`, `HF_TOKEN`, thông tin đăng nhập Drive. Hãy tìm chuỗi `token`, `key`, `password` trong các notebook trước khi chép mã.
- Mã chưa được chạy lại trên GPU trong phiên viết gói này: `apply_patches.py` đã thử trên tệp mẫu (áp, áp lần hai, dừng khi mã khác), còn `run_slo.py` chỉ dựng lệnh khớp args.json. Hãy chạy `SMOKE = True` một lần trước khi tin.
- SLO không tái lập từng bit (cudnn.benchmark bật): chạy lại cùng seed lệch tối đa khoảng 0,04 điểm AUC (đo ở hai lần chạy MAE).
