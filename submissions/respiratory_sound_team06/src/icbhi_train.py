"""
Pipeline huấn luyện + kiểm tra cho ICBHI 2017 (phân loại 4 lớp: Normal / Crackle / Wheeze / Both)
=================================================================================================

Hai giao thức đánh giá:
  official : split chính thức 60/40 (cần file ICBHI_challenge_train_test.txt)  -> so với literature
  lodo     : leave-one-device-out, 4 fold (mỗi fold giữ lại 1 thiết bị làm test)
             - patient-disjoint: bỏ khỏi tập train mọi chu kỳ của bệnh nhân có mặt trong test
             - validation (early stopping) luôn lấy từ tập train, chia theo bệnh nhân

Mô hình: logreg, svm, rf  (đặc trưng thủ công: MFCC + delta + phổ)   -> chạy nhanh, không cần GPU
         cnn, crnn        (log-Mel 64 x ~157, PyTorch)                -> nên bật GPU trên Colab

Cách dùng trên Colab:
  # 1) baseline cổ điển, cả 2 giao thức, 1 seed
  !python icbhi_train.py --data <DATA_DIR> --out <OUT_DIR> --models logreg,svm,rf --protocols lodo,official --seeds 1
  # 2) deep learning (thử 1 seed + 3 epoch trước để chắc chắn chạy được)
  !python icbhi_train.py --data <DATA_DIR> --out <OUT_DIR> --models cnn,crnn --epochs 3 --seeds 1
  # 3) chạy thật
  !python icbhi_train.py --data <DATA_DIR> --out <OUT_DIR> --models cnn,crnn --epochs 30 --seeds 3
  # 4) gom kết quả
  !python icbhi_train.py --summary --out <OUT_DIR>

Đối chứng nên chạy thêm (mỗi lần có một "tag" riêng trong results.csv):
  --copd_only          chỉ dùng bệnh nhân COPD (cùng bệnh lý, tách ảnh hưởng thiết bị khỏi ảnh hưởng quần thể)
  --no_bandpass        bỏ band-pass
  --norm peak          chuẩn hoá biên độ đỉnh từng chu kỳ
  --no_specaugment     tắt SpecAugment khi train cnn/crnn (so sánh ablation augmentation; không ảnh hưởng
                       logreg/svm/rf vì các mô hình này không dùng SpecAugment)

MỚI (bản vá này):
  - Mọi lần chạy giờ đều tính thêm AUC (macro, one-vs-rest), Brier score (nhiều lớp) và calibration
    slope/intercept (nhị phân bất thường-vs-Normal) -> cột auc_macro_ovr, brier, calib_slope_abnormal,
    calib_intercept_abnormal trong results.csv. SVM giờ bật probability=True để có predict_proba
    (CHẠY CHẬM HƠN ĐÁNG KỂ so với bản cũ, do Platt scaling dùng CV nội bộ).
  - `tag` đã đổi để có thêm "spec=..." -> CÁC DÒNG results.csv CŨ (tag không có "spec=") sẽ KHÔNG được
    coi là đã chạy nữa; chạy lại script sẽ ghi THÊM dòng mới (không ghi đè dòng cũ). Cache đặc trưng
    (.npz) không đổi tên nên vẫn được tái sử dụng bình thường, không phải trích đặc trưng lại.

Chương trình tự bỏ qua các lần chạy đã có trong results.csv (theo đúng tag mới), nên nếu Colab bị ngắt
thì chạy lại cùng lệnh để tiếp tục.
"""
import argparse
import glob
import os
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

CLASSES = ["Normal", "Crackle", "Wheeze", "Both"]
EXPECTED_DEVICES = {"AKGC417L", "Litt3200", "LittC2SE", "Meditron"}   # giống icbhi_deep_eda.py
C2I = {c: i for i, c in enumerate(CLASSES)}


# ---------------------------------------------------------------------------
# 1. ĐỌC DỮ LIỆU (giống script EDA)
# ---------------------------------------------------------------------------
def find_file(data_dir, *names):
    wanted = {n.lower() for n in names}
    for root, _, files in os.walk(data_dir):
        for f in files:
            if f.lower() in wanted:
                return os.path.join(root, f)
    up = os.path.abspath(data_dir)
    for _ in range(2):
        up = os.path.dirname(up)
        if os.path.isdir(up):
            for f in os.listdir(up):
                if f.lower() in wanted and os.path.isfile(os.path.join(up, f)):
                    return os.path.join(up, f)
    return None


def find_audio_dir(data_dir):
    pref = os.path.join(data_dir, "audio_and_txt_files")
    if os.path.isdir(pref) and glob.glob(os.path.join(pref, "*.wav")):
        return pref
    for root, _, files in os.walk(data_dir):
        if any(f.lower().endswith(".wav") for f in files):
            return root
    return None


def load_cycles(data_dir):
    audio_dir = find_audio_dir(data_dir)
    if audio_dir is None:
        sys.exit(f"Không thấy file .wav trong {data_dir}")

    diag_path = find_file(data_dir, "ICBHI_Challenge_diagnosis.txt", "patient_diagnosis.csv")
    if diag_path is None:
        sys.exit("Thiếu file chẩn đoán (ICBHI_Challenge_diagnosis.txt hoặc patient_diagnosis.csv)")
    diag = pd.read_csv(diag_path, sep=r"[\t,]", engine="python", header=None, usecols=[0, 1],
                       names=["patient_id", "diagnosis"], dtype=str)

    split_path = find_file(data_dir, "ICBHI_challenge_train_test.txt")
    if split_path is None:
        print("[CẢNH BÁO] Không thấy ICBHI_challenge_train_test.txt -> giao thức 'official' sẽ bị bỏ qua.")
        split = pd.DataFrame(columns=["stem", "split"])
    else:
        split = pd.read_csv(split_path, sep=r"\s+", header=None, names=["stem", "split"])

    rows = []
    for txt in sorted(glob.glob(os.path.join(audio_dir, "*.txt"))):
        stem = os.path.splitext(os.path.basename(txt))[0]
        if not re.match(r"^\d+_\w+_\w+_\w+_\w+$", stem):
            continue
        patient_id, _, loc, mode, device = stem.split("_")[:5]
        cyc = pd.read_csv(txt, sep=r"\s+", header=None, names=["start", "end", "crackle", "wheeze"])
        for _, c in cyc.iterrows():
            label = "Both" if (c.crackle and c.wheeze) else "Crackle" if c.crackle else "Wheeze" if c.wheeze else "Normal"
            rows.append({"patient_id": patient_id, "stem": stem, "device": device, "location": loc,
                         "start": float(c.start), "end": float(c.end), "label": label})
    if not rows:
        sys.exit(f"Không đọc được chu kỳ nào. Trong {audio_dir} cần có file annotation .txt đi kèm .wav")
    df = pd.DataFrame(rows)

    # --- kiểm tra an toàn (giống icbhi_deep_eda.py): cột thiết bị phải đúng 4 giá trị ---
    found = set(df.device.unique())
    if not found <= EXPECTED_DEVICES:
        sys.exit(f"[LỖI] Cột 'device' có giá trị lạ: {sorted(found)}. Cần là {sorted(EXPECTED_DEVICES)}. "
                 f"Thiết bị là trường THỨ 5 của tên file (stem.split('_')[4]); 'sc'/'mc' là chế độ ghi.")
    print(f"[OK] Thiết bị tìm thấy: {sorted(found)}")

    # --- recording nào thiếu file .wav thì bỏ (cảnh báo) ---
    have_wav = {st for st in df.stem.unique() if os.path.exists(os.path.join(audio_dir, st + ".wav"))}
    miss = sorted(set(df.stem.unique()) - have_wav)
    if miss:
        print(f"[CẢNH BÁO] {len(miss)} recording có annotation nhưng thiếu .wav, đã bỏ: {miss[:5]}...")
        df = df[df.stem.isin(have_wav)]

    df = df.merge(diag, on="patient_id", how="left").merge(split, on="stem", how="left")
    if split_path is not None:
        n_nan = int(df.split.isna().sum())
        print(f"[INFO] Split chính thức: train={int((df.split == 'train').sum())} chu kỳ, "
              f"test={int((df.split == 'test').sum())} chu kỳ, chưa có nhãn split={n_nan}")
        if n_nan:
            print("[CẢNH BÁO] Có chu kỳ không khớp tên file trong file split (có thể file split dùng tên cũ). "
                  "Các chu kỳ này bị bỏ khỏi giao thức 'official'.")
    if df.diagnosis.isna().any():
        print(f"[CẢNH BÁO] {int(df.diagnosis.isna().sum())} chu kỳ không có chẩn đoán (patient_id không khớp).")
    df["y"] = df.label.map(C2I)
    return df.reset_index(drop=True), audio_dir


# ---------------------------------------------------------------------------
# 2. TIỀN XỬ LÝ + TRÍCH ĐẶC TRƯNG (có cache để không phải tính lại)
# ---------------------------------------------------------------------------
def bandpass(y, sr, lo=50.0, hi=1900.0):
    from scipy.signal import butter, sosfiltfilt
    hi = min(hi, 0.95 * sr / 2)
    sos = butter(4, [lo, hi], btype="band", fs=sr, output="sos")
    return sosfiltfilt(sos, y)


def fix_length(seg, n):
    if len(seg) == 0:
        return np.zeros(n, dtype=np.float32)
    if len(seg) < n:                                   # pad lặp (không pad 0) để độ dài gốc không lộ ra
        seg = np.tile(seg, int(np.ceil(n / len(seg))))
    return seg[:n]


def cycle_features(seg, sr, n_mels):
    import librosa
    mel = librosa.feature.melspectrogram(y=seg, sr=sr, n_fft=512, hop_length=128, n_mels=n_mels,
                                         fmin=50, fmax=sr / 2)
    logmel = librosa.power_to_db(mel, ref=1.0, top_db=80.0)
    mfcc = librosa.feature.mfcc(S=logmel, n_mfcc=20)
    dlt = librosa.feature.delta(mfcc, width=9)
    extra = [librosa.feature.spectral_centroid(y=seg, sr=sr, n_fft=512, hop_length=128),
             librosa.feature.spectral_bandwidth(y=seg, sr=sr, n_fft=512, hop_length=128),
             librosa.feature.spectral_rolloff(y=seg, sr=sr, n_fft=512, hop_length=128),
             librosa.feature.zero_crossing_rate(seg, frame_length=512, hop_length=128),
             librosa.feature.rms(y=seg, frame_length=512, hop_length=128)]
    vec = np.concatenate([mfcc.mean(1), mfcc.std(1), dlt.mean(1), dlt.std(1)]
                         + [np.array([e.mean(), e.std()]) for e in extra])
    return logmel.astype(np.float16), vec.astype(np.float32)


def get_features(df, audio_dir, args):
    import librosa
    key = f"feat_sr{args.sr}_dur{args.dur}_bp{int(not args.no_bandpass)}_norm{args.norm}_mel{args.n_mels}.npz"
    cache = os.path.join(args.out, key)
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if len(z["vec"]) == len(df) and np.allclose(z["start"], df.start.values):
            print(f"[CACHE] dùng lại đặc trưng: {cache}")
            return z["mel"], z["vec"]
        print("[CACHE] không khớp dữ liệu hiện tại -> tính lại")

    n = int(args.dur * args.sr)
    mels, vecs = [None] * len(df), [None] * len(df)
    t0 = time.time()
    for k, (stem, g) in enumerate(df.groupby("stem")):
        y, _ = librosa.load(os.path.join(audio_dir, stem + ".wav"), sr=args.sr)
        if not args.no_bandpass:
            y = bandpass(y, args.sr)
        for i, r in g.iterrows():
            seg = fix_length(y[int(r.start * args.sr): int(r.end * args.sr)], n)
            seg = seg - seg.mean()
            if args.norm == "peak":
                seg = seg / (np.abs(seg).max() + 1e-8)
            mels[i], vecs[i] = cycle_features(seg.astype(np.float32), args.sr, args.n_mels)
        if (k + 1) % 100 == 0:
            print(f"  đã xử lý {k + 1} recording ({time.time() - t0:.0f}s)")
    mel, vec = np.stack(mels), np.stack(vecs)
    os.makedirs(args.out, exist_ok=True)
    np.savez(cache, mel=mel, vec=vec, start=df.start.values)
    print(f"[CACHE] đã lưu: {cache}  | mel {mel.shape}, vec {vec.shape}")
    return mel, vec


# ---------------------------------------------------------------------------
# 3. GIAO THỨC
# ---------------------------------------------------------------------------
# Official 60/40 split của ICBHI để hai bệnh nhân này ở cả train và test. Chỉ riêng protocol
# "official" được phép; mọi cặp tập khác phải rời nhau hoàn toàn theo mã bệnh nhân.
KNOWN_OFFICIAL_OVERLAP = frozenset({"156", "218"})


def assert_patient_disjoint(train_pat, test_pat, what, allowed=frozenset()):
    """Dừng chương trình nếu có bệnh nhân nằm ở cả hai tập (ngoài danh sách đã khai báo)."""
    train_ids, test_ids = set(train_pat) - set(allowed), set(test_pat)
    assert train_ids.isdisjoint(test_ids), f"DATA LEAKAGE ({what}): {sorted(train_ids & test_ids)} ở cả hai tập"


def make_folds(df, protocol):
    """Trả về list (tên fold, chỉ số train, chỉ số test, số chu kỳ bị loại khỏi train)."""
    if protocol == "official":
        if df.split.isna().all():
            print("[BỎ QUA] 'official': chưa có file split chính thức.")
            return []
        tr = np.where(df.split == "train")[0]
        te = np.where(df.split == "test")[0]
        assert_patient_disjoint(df.patient_id.iloc[tr], df.patient_id.iloc[te], "official train/test",
                                allowed=KNOWN_OFFICIAL_OVERLAP)
        print(f"[official] train={len(tr)} chu kỳ, test={len(te)} chu kỳ, bỏ qua {int(df.split.isna().sum())} chu kỳ chưa có nhãn split")
        return [("official", tr, te, 0)]
    folds = []
    for dev in sorted(df.device.unique()):
        te = np.where(df.device == dev)[0]
        test_pat = set(df.patient_id.iloc[te])
        other = df.device != dev
        overlap = other & df.patient_id.isin(test_pat)
        tr = np.where(other & ~overlap)[0]
        assert_patient_disjoint(df.patient_id.iloc[tr], df.patient_id.iloc[te], f"lodo_{dev} train/test")
        folds.append((f"lodo_{dev}", tr, te, int(overlap.sum())))
    return folds


# ---------------------------------------------------------------------------
# 4. METRIC
# ---------------------------------------------------------------------------
def icbhi_metrics(y, p):
    normal = y == 0
    sp = (p[normal] == 0).mean() if normal.any() else np.nan           # Specificity: đúng lớp Normal
    ab = ~normal
    se = (p[ab] == y[ab]).mean() if ab.any() else np.nan               # Sensitivity: đúng đúng lớp bất thường
    return se, sp, (se + sp) / 2


def bootstrap_ci(y, p, pat, n_boot=200, seed=0):
    rng = np.random.default_rng(seed)
    ups = np.unique(pat)
    groups = {u: np.where(pat == u)[0] for u in ups}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(ups, len(ups), replace=True)
        idx = np.concatenate([groups[u] for u in pick])
        v = icbhi_metrics(y[idx], p[idx])[2]
        if not np.isnan(v):
            vals.append(v)
    return (np.percentile(vals, 2.5), np.percentile(vals, 97.5)) if vals else (np.nan, np.nan)


def expand_proba(proba, classes_present, n_classes=4):
    """Đưa predict_proba về đúng n_classes cột (0..n_classes-1); lớp vắng mặt trong tập train
    (hiếm, có thể xảy ra với --copd_only hoặc fold nhỏ) được gán xác suất 0 ở cột đó."""
    full = np.zeros((proba.shape[0], n_classes), dtype=np.float64)
    full[:, np.asarray(classes_present, dtype=int)] = proba
    return full


def multiclass_brier(y, proba):
    """Brier score nhiều lớp = trung bình (theo mẫu) của tổng bình phương sai số giữa xác suất dự
    đoán và vector one-hot thật. 0 = hoàn hảo; càng nhỏ càng tốt (tối đa có thể = 2)."""
    onehot = np.zeros_like(proba)
    onehot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def calibration_slope_abnormal(y, proba):
    """Calibration slope cho bài toán nhị phân 'bất thường vs Normal' (lớp 0 = Normal), cùng cách
    làm với slide '88-feature' (so sánh được): hồi quy logistic 1 biến y_bin ~ logit(P(bất thường)).
    Slope = 1 là hiệu chỉnh hoàn hảo; < 1 nghĩa là mô hình quá tự tin, > 1 là chưa đủ tự tin."""
    from sklearn.linear_model import LogisticRegression
    y_bin = (y != 0).astype(int)
    if len(np.unique(y_bin)) < 2:
        return np.nan, np.nan
    p_abn = np.clip(1.0 - proba[:, 0], 1e-6, 1 - 1e-6)
    logit = np.log(p_abn / (1 - p_abn)).reshape(-1, 1)
    try:
        clf = LogisticRegression().fit(logit, y_bin)
        return float(clf.coef_[0, 0]), float(clf.intercept_[0])
    except Exception:
        return np.nan, np.nan


def evaluate(y, p, pat, proba=None):
    from sklearn.metrics import f1_score, recall_score, roc_auc_score
    se, sp, score = icbhi_metrics(y, p)
    lo, hi = bootstrap_ci(y, p, pat)
    rec = recall_score(y, p, labels=[0, 1, 2, 3], average=None, zero_division=0)
    out = {"se": se, "sp": sp, "icbhi": score, "ci_lo": lo, "ci_hi": hi,
           "macro_f1": f1_score(y, p, labels=[0, 1, 2, 3], average="macro", zero_division=0),
           "acc": float((y == p).mean()),
           **{f"rec_{c}": r for c, r in zip(CLASSES, rec)}}
    if proba is not None:
        try:
            out["auc_macro_ovr"] = roc_auc_score(y, proba, labels=[0, 1, 2, 3], multi_class="ovr", average="macro")
        except Exception:
            out["auc_macro_ovr"] = np.nan
        out["brier"] = multiclass_brier(y, proba)
        slope, intercept = calibration_slope_abnormal(y, proba)
        out["calib_slope_abnormal"] = slope
        out["calib_intercept_abnormal"] = intercept
    else:
        out["auc_macro_ovr"] = np.nan
        out["brier"] = np.nan
        out["calib_slope_abnormal"] = np.nan
        out["calib_intercept_abnormal"] = np.nan
    return out


# ---------------------------------------------------------------------------
# 5. MÔ HÌNH CỔ ĐIỂN
# ---------------------------------------------------------------------------
def fit_predict_sklearn(name, Xtr, ytr, Xte, seed):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    if name == "logreg":
        clf = LogisticRegression(max_iter=3000, class_weight="balanced")
    elif name == "svm":
        # probability=True bật Platt scaling (5-fold CV nội bộ) để có predict_proba cho AUC/Brier/
        # calibration -> CHẠY CHẬM HƠN ĐÁNG KỂ so với bản trước (có thể gấp vài lần).
        clf = SVC(C=1.0, kernel="rbf", class_weight="balanced", random_state=seed, probability=True)
    else:
        clf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                     n_jobs=-1, random_state=seed)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    proba = expand_proba(clf.predict_proba(Xte), clf.classes_)
    return pred, proba


# ---------------------------------------------------------------------------
# 6. MÔ HÌNH DEEP LEARNING (PyTorch)
# ---------------------------------------------------------------------------
def build_net(kind, n_classes=4):
    import torch.nn as nn

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(block(1, 16), block(16, 32), block(32, 64), block(64, 128))
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.drop = nn.Dropout(0.3)
            self.fc = nn.Linear(128, n_classes)

        def forward(self, x):
            x = self.pool(self.f(x)).flatten(1)
            return self.fc(self.drop(x))

    class CRNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(block(1, 16), block(16, 32), block(32, 64))
            self.pool_f = nn.AdaptiveAvgPool2d((1, None))          # gộp trục tần số, giữ trục thời gian
            self.rnn = nn.GRU(64, 64, batch_first=True, bidirectional=True)
            self.drop = nn.Dropout(0.3)
            self.fc = nn.Linear(128, n_classes)

        def forward(self, x):
            x = self.pool_f(self.f(x)).squeeze(2).transpose(1, 2)   # B, T', 64
            o, _ = self.rnn(x)
            return self.fc(self.drop(o.mean(1)))

    return CNN() if kind == "cnn" else CRNN()


def spec_augment(x, F=8, T=20):
    x = x.clone()
    _, _, fm, tm = x.shape
    for b in range(x.shape[0]):
        f = np.random.randint(0, F + 1)
        f0 = np.random.randint(0, max(1, fm - f))
        x[b, :, f0:f0 + f, :] = 0
        t = np.random.randint(0, T + 1)
        t0 = np.random.randint(0, max(1, tm - t))
        x[b, :, :, t0:t0 + t] = 0
    return x


def fit_predict_dl(kind, Xtr, ytr, ptr, Xte, seed, args):
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        sys.exit("Chưa cài PyTorch. Trên Colab đã có sẵn; chạy máy khác thì: pip install torch")
    from sklearn.metrics import f1_score
    from sklearn.model_selection import GroupShuffleSplit

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # validation: chia theo bệnh nhân, chỉ từ các thiết bị dùng để train
    tr_i, va_i = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed).split(Xtr, ytr, groups=ptr))
    assert_patient_disjoint(ptr[tr_i], ptr[va_i], f"{kind} train/validation")
    mean, std = Xtr[tr_i].mean(), Xtr[tr_i].std() + 1e-6

    def to_t(a):
        return torch.tensor((a - mean) / std, dtype=torch.float32).unsqueeze(1)

    Xt, Xv, Xe = to_t(Xtr[tr_i]), to_t(Xtr[va_i]), to_t(Xte)
    yt, yv = torch.tensor(ytr[tr_i]), ytr[va_i]

    counts = np.bincount(ytr[tr_i], minlength=4)
    w = torch.tensor(counts.sum() / (4 * np.maximum(counts, 1)), dtype=torch.float32, device=dev)
    net = build_net(kind).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(weight=w)

    def predict(X):
        net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 256):
                out.append(net(X[i:i + 256].to(dev)).argmax(1).cpu())
        return torch.cat(out).numpy()

    def predict_proba(X):
        net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 256):
                logits = net(X[i:i + 256].to(dev))
                out.append(torch.softmax(logits, dim=1).cpu())
        return torch.cat(out).numpy()

    best, best_state, bad = -1.0, None, 0
    for ep in range(args.epochs):
        net.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(perm), args.bs):
            idx = perm[i:i + args.bs]
            xb = Xt[idx]
            if not args.no_specaugment:
                xb = spec_augment(xb)
            xb, yb = xb.to(dev), yt[idx].to(dev)
            opt.zero_grad()
            loss_fn(net(xb), yb).backward()
            opt.step()
        f1 = f1_score(yv, predict(Xv), labels=[0, 1, 2, 3], average="macro", zero_division=0)
        if f1 > best:
            best, bad = f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    net.load_state_dict(best_state)
    return predict(Xe), predict_proba(Xe)


# ---------------------------------------------------------------------------
# 7. TỔNG HỢP KẾT QUẢ
# ---------------------------------------------------------------------------
def summarize(out):
    path = os.path.join(out, "results.csv")
    if not os.path.exists(path):
        sys.exit(f"Chưa có {path}")
    r = pd.read_csv(path)
    pd.set_option("display.width", 200)
    for tag, g in r.groupby("tag"):
        print(f"\n################ {tag} ################")
        lodo = g[g.fold.str.startswith("lodo_")]
        if len(lodo):
            piv = lodo.pivot_table(index="model", columns="fold", values="icbhi", aggfunc="mean")
            print("\nICBHI Score theo thiết bị bị giữ ra (trung bình các seed):")
            print(piv.round(3))
            per_seed = lodo.groupby(["model", "seed"]).agg(icbhi=("icbhi", "mean"), f1=("macro_f1", "mean")).reset_index()
            agg = per_seed.groupby("model").agg(lodo_icbhi=("icbhi", "mean"), lodo_icbhi_std=("icbhi", "std"),
                                                lodo_f1=("f1", "mean"))
        else:
            agg = pd.DataFrame()
        off = g[g.fold == "official"].groupby("model").agg(official_icbhi=("icbhi", "mean"), official_f1=("macro_f1", "mean"))
        tab = off.join(agg, how="outer") if len(agg) else off
        if "official_icbhi" in tab and "lodo_icbhi" in tab:
            tab["gap_official_minus_lodo"] = tab.official_icbhi - tab.lodo_icbhi
        print("\nTổng hợp (official vs trung bình LODO):")
        print(tab.round(3))
        if "auc_macro_ovr" in g.columns:
            cal = g.groupby("model").agg(auc_macro_ovr=("auc_macro_ovr", "mean"), brier=("brier", "mean"),
                                         calib_slope=("calib_slope_abnormal", "mean"))
            print("\nAUC / Brier / calibration slope (trung bình các fold+seed, tag này):")
            print(cal.round(3))


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="thư mục ICBHI")
    ap.add_argument("--out", default="./runs", help="thư mục lưu cache + results.csv (nên để trên Drive)")
    ap.add_argument("--models", default="logreg,svm,rf")
    ap.add_argument("--protocols", default="lodo,official")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--sr", type=int, default=4000)
    ap.add_argument("--dur", type=float, default=5.0)
    ap.add_argument("--n_mels", type=int, default=64)
    ap.add_argument("--norm", choices=["none", "peak"], default="none")
    ap.add_argument("--no_bandpass", action="store_true")
    ap.add_argument("--copd_only", action="store_true")
    ap.add_argument("--no_specaugment", action="store_true",
                     help="tắt SpecAugment khi train cnn/crnn (ablation augmentation)")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if args.summary:
        return summarize(args.out)
    if not args.data:
        sys.exit("Thiếu --data <thư mục ICBHI>")

    df, audio_dir = load_cycles(args.data)
    print(f"[INFO] {len(df)} chu kỳ, {df.patient_id.nunique()} bệnh nhân | audio: {audio_dir}")
    mel, vec = get_features(df, audio_dir, args)
    if args.copd_only:
        keep = np.where(df.diagnosis == "COPD")[0]
        df, mel, vec = df.iloc[keep].reset_index(drop=True), mel[keep], vec[keep]
        print(f"[INFO] copd_only: còn {len(df)} chu kỳ, {df.patient_id.nunique()} bệnh nhân")

    tag = (f"norm={args.norm},bp={int(not args.no_bandpass)},copd={int(args.copd_only)},"
           f"spec={int(not args.no_specaugment)}")
    if args.dur != 5.0:
        tag += f",dur={args.dur}"
    res_path = os.path.join(args.out, "results.csv")
    done = set()
    if os.path.exists(res_path):
        old = pd.read_csv(res_path)
        done = set(zip(old.tag, old.model, old.fold, old.seed))

    y, pat = df.y.values, df.patient_id.values
    for seed in range(args.seeds):
        for protocol in args.protocols.split(","):
            for fold, tr, te, removed in make_folds(df, protocol):
                for model in args.models.split(","):
                    if (tag, model, fold, seed) in done:
                        continue
                    if len(te) == 0 or len(tr) == 0:
                        continue
                    t0 = time.time()
                    if model in ("logreg", "svm", "rf"):
                        pred, proba = fit_predict_sklearn(model, vec[tr], y[tr], vec[te], seed)
                    else:
                        pred, proba = fit_predict_dl(model, mel[tr].astype(np.float32), y[tr], pat[tr],
                                                     mel[te].astype(np.float32), seed, args)
                    m = evaluate(y[te], pred, pat[te], proba=proba)
                    row = {"tag": tag, "model": model, "fold": fold, "seed": seed, "n_train": len(tr),
                           "n_test": len(te), "n_removed_from_train": removed, **m, "secs": round(time.time() - t0, 1)}
                    pd.DataFrame([row]).to_csv(res_path, mode="a", header=not os.path.exists(res_path), index=False)
                    print(f"[{fold:>16}] {model:>6} seed{seed}: ICBHI={m['icbhi']:.3f} "
                          f"(Se={m['se']:.3f}, Sp={m['sp']:.3f}) macroF1={m['macro_f1']:.3f} "
                          f"AUC={m['auc_macro_ovr']:.3f} Brier={m['brier']:.3f} "
                          f"| train={len(tr)} test={len(te)} | {row['secs']}s")
    print(f"\nKết quả: {res_path}   |   gom bảng: python icbhi_train.py --summary --out {args.out}")


if __name__ == "__main__":
    main()
