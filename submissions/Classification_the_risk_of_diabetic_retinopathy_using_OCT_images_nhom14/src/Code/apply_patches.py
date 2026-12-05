"""Áp hai bản vá lên train.py / models.py của oct_dr_pipeline_v7 (idempotent).

  --no_aug     : tắt tăng cường độ sáng (train.py)
  --norm_half  : chuẩn hóa mean = std = 0,5 thay vì mean/std ImageNet (models.py + train.py)

Dùng:  python apply_patches.py /kaggle/working/proj
Nếu mã gốc khác bản đã xem, script DỪNG (assert) thay vì vá bừa.
"""
import os, sys

proj = sys.argv[1] if len(sys.argv) > 1 else '/kaggle/working/proj'
pt, pm = os.path.join(proj, 'train.py'), os.path.join(proj, 'models.py')
t = open(pt, encoding='utf-8').read()
m = open(pm, encoding='utf-8').read()

# ---- 1) --no_aug (train.py)
if '--no_aug' not in t:
    a1 = 'p.add_argument("--max_n", type=int, default=None, help="debug: limit samples per split")'
    b1 = a1 + '\n    p.add_argument("--no_aug", action="store_true", help="ablation: no brightness augmentation (cache path)")'
    a2 = 'CachedFV(a.cache, "train", True, a.max_n)'
    b2 = 'CachedFV(a.cache, "train", not a.no_aug, a.max_n)'
    assert t.count(a1) == 1 and t.count(a2) == 1, 'train.py khác bản đã xem (no_aug), dừng'
    t = t.replace(a1, b1).replace(a2, b2)

# ---- 2) --norm_half (models.py + train.py)
if 'norm_half' not in m:
    a1 = 'drop_path=0.0, imagenet_norm=False):'
    b1 = 'drop_path=0.0, imagenet_norm=False, norm_half=False):'
    a2 = ('        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))\n'
          '        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))')
    b2 = ('        _mu, _sd = ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]) if norm_half else '
          '([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])\n'
          '        self.register_buffer("mean", torch.tensor(_mu).view(1, 3, 1, 1))\n'
          '        self.register_buffer("std", torch.tensor(_sd).view(1, 3, 1, 1))')
    a3 = 'getattr(args, "imagenet_norm", False))'
    b3 = 'getattr(args, "imagenet_norm", False), getattr(args, "norm_half", False))'
    for a in (a1, a2, a3):
        assert m.count(a) == 1, f'models.py: khớp {m.count(a)} lần cho: {a[:60]}'
    m = m.replace(a1, b1).replace(a2, b2).replace(a3, b3)
if '--norm_half' not in t:
    a4 = '    p.add_argument("--imagenet_norm", action="store_true")'
    b4 = a4 + '\n    p.add_argument("--norm_half", action="store_true", help="mean=std=0.5 (timm augreg weights)")'
    assert t.count(a4) == 1, 'train.py: dòng --imagenet_norm khớp sai số lần'
    t = t.replace(a4, b4)

open(pt, 'w', encoding='utf-8').write(t)
open(pm, 'w', encoding='utf-8').write(m)
assert '--no_aug' in t and 'not a.no_aug' in t and '--norm_half' in t and 'norm_half' in m
print('OK: train.py và models.py đã có --no_aug và --norm_half')
