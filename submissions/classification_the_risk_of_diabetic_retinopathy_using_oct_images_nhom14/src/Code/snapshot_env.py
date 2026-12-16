"""Chạy trên Kaggle SAU khi đã áp bản vá: lưu nguyên mã đã dùng + phiên bản thư viện.
Kết quả: /kaggle/working/code_snapshot.zip  (tải về rồi đưa lên Drive).
  python snapshot_env.py /kaggle/working/proj
"""
import hashlib, os, platform, shutil, subprocess, sys

proj = sys.argv[1] if len(sys.argv) > 1 else '/kaggle/working/proj'
out = '/kaggle/working/code_snapshot'
shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
lines = []
for f in sorted(os.listdir(proj)):
    if f.endswith('.py'):
        shutil.copy(os.path.join(proj, f), out)
        lines.append(f'{hashlib.md5(open(os.path.join(proj, f), "rb").read()).hexdigest()}  {f}')
open(os.path.join(out, 'MD5SUMS.txt'), 'w').write('\n'.join(lines) + '\n')
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout
env = [f'python {platform.python_version()}',
       sh('pip freeze | grep -i -E "^(torch|torchvision|timm|numpy|scipy|scikit-learn|pandas|matplotlib|pillow|safetensors|huggingface)"'),
       sh('nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv'), sh('nvcc --version | tail -1')]
open(os.path.join(out, 'ENV.txt'), 'w').write('\n'.join(env))
open(os.path.join(out, 'pip_freeze_full.txt'), 'w').write(sh('pip freeze'))
shutil.make_archive('/kaggle/working/code_snapshot', 'zip', out)
print('\n'.join(lines)); print(env[0]); print(env[1]); print('-> /kaggle/working/code_snapshot.zip')
