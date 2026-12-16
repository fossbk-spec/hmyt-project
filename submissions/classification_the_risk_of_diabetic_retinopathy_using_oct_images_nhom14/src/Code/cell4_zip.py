# %% Cell 4 - nén kết quả (bỏ checkpoint .pt) rồi tải từ tab Output
import subprocess
NAME = f"{CONFIG}_s{''.join(map(str, SEEDS))}"
r = subprocess.run(f'cd /kaggle/working && rm -rf runs/smoke* && zip -rq results_{NAME}.zip runs -x "*.pt" && ls -la results_{NAME}.zip', shell=True, capture_output=True, text=True)
print(r.stdout, r.stderr)
