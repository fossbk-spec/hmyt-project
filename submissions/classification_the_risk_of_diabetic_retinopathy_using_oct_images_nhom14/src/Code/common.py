"""Nạp kết quả (results_*.zip) và các hàm thống kê dùng chung. Không cần GPU."""
import glob, json, os, re, zipfile
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

# tên cấu hình  <-  mẫu tên tệp zip (kiểm tra theo thứ tự)
PATTERNS = [
    ('MAE_aug_rerun', r'results_slo_aug_mae_e20_s012_1\.zip|results_slo_aug_mae_e20_s012 \(1\)\.zip'),
    ('IN_n05_aug',    r'results_slo_aug_augreg2_in21k_ft_in1k_n05_'),
    ('IN_n05_noaug',  r'results_slo_noaug_augreg2_in21k_ft_in1k_n05_'),
    ('IN_old_noaug',  r'results_slo_noaug_augreg2_in21k_ft_in1k_e20_'),
    ('MAE_aug',       r'results_slo_aug_mae_e20_s(012|34)\.zip'),
    ('MAE_noaug',     r'results_slo_noaug_mae_e20_'),
    ('IN_old_aug',    r'results_slo_imagenet_e20_'),
]

def unpack(results_dir, work):
    """Giải nén mọi results_*.zip (kể cả zip lồng trong zip tải từ Drive) vào work/<cfg>/..."""
    os.makedirs(work, exist_ok=True)
    seen = set()
    def handle(path_or_bytes, name):
        for cfg, pat in PATTERNS:
            if re.search(pat, name):
                dest = os.path.join(work, cfg, re.sub(r'\W+', '_', name))
                if dest in seen: return
                seen.add(dest)
                z = zipfile.ZipFile(path_or_bytes); z.extractall(dest); return
        # zip lồng (ví dụ drive-download...zip): mở và xử lý các zip bên trong
        try:
            z = zipfile.ZipFile(path_or_bytes)
        except Exception:
            return
        for n in z.namelist():
            if n.lower().endswith('.zip'):
                import io; handle(io.BytesIO(z.read(n)), os.path.basename(n))
    for f in sorted(glob.glob(os.path.join(results_dir, '**', '*.zip'), recursive=True)):
        handle(f, os.path.basename(f))

def load(work):
    D = {}
    for cfg_dir in sorted(glob.glob(os.path.join(work, '*'))):
        cfg = os.path.basename(cfg_dir); D[cfg] = {}
        for p in glob.glob(os.path.join(cfg_dir, '**', 'preds.npz'), recursive=True):
            s = int(re.search(r'seed(\d+)', p).group(1))
            d = dict(np.load(p, allow_pickle=True))
            rj = os.path.join(os.path.dirname(p), 'results.json')
            d['best_epoch'] = json.load(open(rj)).get('best_epoch') if os.path.exists(rj) else None
            d['dir'] = os.path.dirname(p); D[cfg][s] = d
    return D

def midrank(x):
    o = np.argsort(x); z = x[o]; n = len(x); T = np.zeros(n); i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]: j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1; i = j
    R = np.empty(n); R[o] = T; return R

def delong(y, a, b):
    """DeLong ghép cặp cho hiệu AUC(a) - AUC(b) trên cùng mẫu. Trả về (hiệu, p hai phía)."""
    y = y.astype(int); pos = y == 1; m = pos.sum(); n = len(y) - m
    V10 = np.zeros((2, m)); V01 = np.zeros((2, n)); auc = np.zeros(2)
    for i, p in enumerate((a, b)):
        tx, ty, tz = midrank(p[pos]), midrank(p[~pos]), midrank(p)
        auc[i] = (tz[pos].sum() - m * (m + 1) / 2) / m / n
        V10[i] = (tz[pos] - tx) / n; V01[i] = 1 - (tz[~pos] - ty) / m
    S = np.cov(V10) / m + np.cov(V01) / n
    d = auc[0] - auc[1]; v = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    return d, 2 * (1 - stats.norm.cdf(abs(d / np.sqrt(v))))

def holm(p):
    p = np.array(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, idx in enumerate(o):
        run = max(run, (m - i) * p[idx]); adj[idx] = min(1, run)
    return adj

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

def ece(y, p, nb=10):
    b = np.minimum((p * nb).astype(int), nb - 1); e = 0
    for i in range(nb):
        m = b == i
        if m.any(): e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e

def hosmer_lemeshow(y, p, g=10):
    s = 0
    for c in np.array_split(np.argsort(p), g):
        n = len(c); ob = y[c].sum(); ex = p[c].sum(); pb = ex / n
        s += (ob - ex) ** 2 / (n * pb * (1 - pb) + 1e-12)
    return s, 1 - stats.chi2.cdf(s, g - 2)

def es_psd(groups, y, p):
    """ES-AUC (%), Mean PSD (%), Max PSD (%) và AUC từng nhóm (%). PSD dùng SD tổng thể (ddof = 0)."""
    au = roc_auc_score(y, p); ag = []
    for g in np.unique(groups):
        m = groups == g
        if 0 < y[m].sum() < m.sum(): ag.append(roc_auc_score(y[m], p[m]))
    ag = np.array(ag)
    return au / (1 + np.abs(au - ag).sum()) * 100, 100 * ag.std() / au, 100 * (ag.max() - ag.min()) / au, ag * 100
