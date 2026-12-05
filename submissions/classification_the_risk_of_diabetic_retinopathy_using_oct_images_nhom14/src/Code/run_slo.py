"""Chạy lại đúng các cấu hình SLO đã nộp trong báo cáo (train.py đã vá bằng apply_patches.py).

  python run_slo.py --list
  python run_slo.py --config IN_n05_aug --seeds 0 1 2 --proj /kaggle/working/proj --cache <thư mục slo_224>
  (thêm --smoke để thử 3 epoch / 512 mẫu)

Mọi cấu hình dùng chung: ViT-B/16, 20 epoch, bs 64, lr 1.25e-4, layer_decay 0.55, drop_path 0.1,
warmup 2, wd 0.01, AMP (đối chiếu args.json từng zip; xem configs/commands.md).
"""
import argparse, os, subprocess, sys, time

CONFIGS = {  # (thẻ timm, --norm_half, --no_aug)
    'IN_n05_aug':   ('vit_base_patch16_224.augreg2_in21k_ft_in1k', True,  False),  # cấu hình ImageNet chính
    'IN_n05_noaug': ('vit_base_patch16_224.augreg2_in21k_ft_in1k', True,  True),
    'IN_old_aug':   ('vit_base_patch16_224.augreg2_in21k_ft_in1k', False, False),  # chuẩn hóa sai (đã loại)
    'IN_old_noaug': ('vit_base_patch16_224.augreg2_in21k_ft_in1k', False, True),
    'MAE_aug':      ('vit_base_patch16_224.mae',                   False, False),
    'MAE_noaug':    ('vit_base_patch16_224.mae',                   False, True),
}
ap = argparse.ArgumentParser()
ap.add_argument('--config', choices=CONFIGS); ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
ap.add_argument('--proj', default='/kaggle/working/proj'); ap.add_argument('--cache'); ap.add_argument('--root', default='/kaggle/working')
ap.add_argument('--out_dir', default='/kaggle/working/runs'); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--list', action='store_true')
a = ap.parse_args()
if a.list or not a.config:
    for k, v in CONFIGS.items(): print(k, v)
    sys.exit()
tag, nh, na = CONFIGS[a.config]
name = f"slo_{'noaug' if na else 'aug'}_{tag.split('.')[-1]}{'_n05' if nh else ''}_e20_s{''.join(map(str, a.seeds))}"
cmd = (['python', 'train.py', '--task', 'fairvision', '--root', a.root, '--cache', a.cache, '--mode', 'slo', '--arch', f'timm:{tag}',
        '--pretrained', '--imagenet_norm'] + (['--norm_half'] if nh else []) +
       ['--bs', '64', '--lr', '1.25e-4', '--layer_decay', '0.55', '--drop_path', '0.1', '--warmup_epochs', '2', '--wd', '0.01', '--amp'] +
       (['--no_aug'] if na else []))
cmd += (['--max_n', '512', '--epochs', '3', '--seeds', '0', '--out', f'{a.out_dir}/smoke'] if a.smoke
        else ['--epochs', '20', '--seeds'] + [str(s) for s in a.seeds] + ['--out', f'{a.out_dir}/{name}'])
print('>>', ' '.join(cmd), flush=True); t0 = time.time()
rc = subprocess.run(cmd, cwd=a.proj).returncode
print(f'returncode={rc} | {(time.time()-t0)/60:.1f} phút | out={a.out_dir}/{name}')
sys.exit(rc)
