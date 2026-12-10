# %% Cell 3 - chạy một cấu hình (đổi CONFIG và SEEDS; SMOKE = True để thử 3 epoch/512 mẫu)
# CONFIG: IN_n05_aug | IN_n05_noaug | MAE_aug | MAE_noaug | IN_old_aug | IN_old_noaug   (xem tools/run_slo.py --list)
CONFIG, SEEDS, SMOKE = 'IN_n05_aug', [0, 1, 2], True
cmd = ['python', f'{TOOLS}/run_slo.py', '--config', CONFIG, '--seeds', *map(str, SEEDS), '--proj', PROJ, '--cache', CSLO, '--root', '/kaggle/working']
if SMOKE: cmd.append('--smoke')
rc = subprocess.run(cmd).returncode
assert rc == 0, 'lỗi, xem log phía trên'
