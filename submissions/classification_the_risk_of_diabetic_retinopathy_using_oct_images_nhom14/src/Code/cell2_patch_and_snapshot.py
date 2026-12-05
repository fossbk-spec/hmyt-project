# %% Cell 2 - áp bản vá (--no_aug, --norm_half) và lưu nguyên mã + phiên bản thư viện
import subprocess
subprocess.run(['python', f'{TOOLS}/apply_patches.py', PROJ], check=True)
subprocess.run(['python', f'{TOOLS}/snapshot_env.py', PROJ], check=True)   # -> /kaggle/working/code_snapshot.zip
