"""Dựng lại lệnh train.py của MỌI lần chạy từ args.json trong các tệp results_*.zip.
Dùng khi notebook gốc đã bị sửa hoặc mất: args.json là nguồn sự thật về cấu hình đã chạy.

  python recover_commands.py <thư mục chứa các results_*.zip> > configs/commands.md
Hoạt động cả với zip của 3D, FIS và OLIVES (miễn là zip có runs/*/args.json).
Khóa no_aug / norm_half THIẾU trong args.json nghĩa là lần chạy đó dùng train.py chưa vá.
"""
import glob, json, os, sys, zipfile

root = sys.argv[1] if len(sys.argv) > 1 else '.'
SKIP = {'resume', 'log_every', 'workers', 'channels_last'}  # không ảnh hưởng kết quả
for z in sorted(glob.glob(os.path.join(root, '**', 'results_*.zip'), recursive=True)):
    with zipfile.ZipFile(z) as f:
        for n in [n for n in f.namelist() if n.endswith('args.json')]:
            a = json.loads(f.read(n))
            cmd = ['python', 'train.py']
            for k, v in a.items():
                if k in SKIP or v is None or v is False or v == [] or v == '':
                    continue
                if v is True:
                    cmd.append(f'--{k}')
                elif isinstance(v, list):
                    cmd += [f'--{k}'] + [str(x) for x in v]
                else:
                    cmd += [f'--{k}', str(v)]
            patched = [k for k in ('no_aug', 'norm_half') if k in a]
            print(f'### {os.path.basename(z)}  ({n})')
            print(f'- khóa vá có trong args.json: {patched or "không (train.py chưa vá)"}')
            print('```\n' + ' '.join(cmd) + '\n```\n')
