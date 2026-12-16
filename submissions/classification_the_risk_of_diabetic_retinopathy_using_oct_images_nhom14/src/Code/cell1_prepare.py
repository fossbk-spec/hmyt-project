# %% Cell 1 - chuẩn bị (Kaggle: Input = dataset fairvision-dr-cache + dataset chứa thư mục code_dr; GPU T4; Internet On)
import glob, os, shutil, subprocess, time, torch

def pick(name, must=''):
    r = [p for p in glob.glob(f'/kaggle/input/**/{name}', recursive=True) if must in p]
    assert len(r) == 1, f'{name} (lọc "{must}"): {len(r)} kết quả -> {r[:5]}'
    return r[0]

assert torch.cuda.is_available(), 'Bật GPU T4 trong Settings > Accelerator'
SRC = os.path.dirname(pick('train.py', 'oct_dr_pipeline_v7'))      # mã nền v7
PROJ = '/kaggle/working/proj'
if not os.path.exists(PROJ): shutil.copytree(SRC, PROJ)
CSLO = os.path.dirname(pick('test_x.npy', 'slo_224'))              # cache SLO
TOOLS = os.path.dirname(pick('apply_patches.py', 'code_dr'))       # code_dr/tools
print('PROJ', PROJ, '| CSLO', CSLO, '| TOOLS', TOOLS)
