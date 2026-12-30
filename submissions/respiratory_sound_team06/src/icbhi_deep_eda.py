"""
Deep EDA cho bộ dữ liệu ICBHI 2017 Respiratory Sound Database  (phiên bản đã sửa)
================================================================================

Mục tiêu: không chỉ đếm số lượng Normal/Crackle/Wheeze/Both, mà đào sâu để
TÌM RA bằng chứng định lượng cho research gap "device generalization".

Cách dùng (Colab):
    !pip -q install librosa soundfile seaborn
    %run /content/icbhi_deep_eda.py /content/respiratory_data

DATA_DIR có thể là thư mục gốc bất kỳ chứa dữ liệu: script tự dò thư mục audio_and_txt_files,
file chẩn đoán, nhân khẩu học và file split chính thức (nếu có).

Các file script cần (tên không phân biệt hoa/thường):
    audio_and_txt_files/*.wav + *.txt     # bắt buộc. Tên: <bệnh nhân>_<lần ghi>_<vị trí>_<sc|mc>_<THIẾT BỊ>
    patient_diagnosis.csv  hoặc  ICBHI_Challenge_diagnosis.txt     # bắt buộc
    demographic_info.txt                                           # tuỳ chọn
    ICBHI_challenge_train_test.txt                                 # tuỳ chọn nhưng RẤT NÊN CÓ
        (KHÔNG có trong bản Kaggle; tải từ trang ICBHI Challenge 2017. Thiếu file này thì
         mục 8 không chạy được và không kiểm tra được thiết bị nằm ở train hay test.)

Thay đổi so với bản trước:
  - Kiểm tra cột thiết bị phải đúng 4 giá trị (AKGC417L, Litt3200, LittC2SE, Meditron).
    Nếu ra 'sc'/'mc' nghĩa là đang đọc nhầm trường "chế độ ghi" -> script dừng và báo lỗi.
  - Mục 8 in thêm SỐ ĐẾM thiết bị x train/test (để kiểm chứng Litt3200 / LittC2SE nằm ở đâu).
  - Mục 6 in thêm phân vị độ dài + tỉ lệ cycle ngắn hơn T giây (để chọn độ dài pad/crop).
  - Mục 10 (LODO) thêm: số cycle từng lớp trong TRAIN, số cycle phải loại để fold patient-disjoint.
  - Mục 11 (device probe) thêm 2 đối chứng: chỉ lớp Normal, và từng cặp thiết bị.
  - Đọc annotation bằng \\s+ (chịu được cả tab lẫn khoảng trắng).
"""

import os
import re
import sys
import glob
import itertools
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

# ---------------------------------------------------------------------------
# 0. CONFIG
# ---------------------------------------------------------------------------
DATA_DIR = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "./ICBHI_database"
OUT_DIR = os.environ.get("EDA_OUT_DIR", "./eda_outputs")      # có thể đặt thành thư mục trên Drive
EXPECTED_DEVICES = {"AKGC417L", "Litt3200", "LittC2SE", "Meditron"}
CLASSES = ["Normal", "Crackle", "Wheeze", "Both"]
LOCATION_MAP = {
    "Tc": "Trachea", "Al": "Anterior left", "Ar": "Anterior right",
    "Pl": "Posterior left", "Pr": "Posterior right",
    "Ll": "Lateral left", "Lr": "Lateral right",
}


def find_file(*names):
    """Tìm file (không phân biệt hoa/thường) trong DATA_DIR và mọi thư mục con,
    rồi trong thư mục cha và ông (chỉ xem file nằm ngay đó, không quét sâu)."""
    wanted = {n.lower() for n in names}
    for root, _, files in os.walk(DATA_DIR):
        for f in files:
            if f.lower() in wanted:
                return os.path.join(root, f)
    up = os.path.abspath(DATA_DIR)
    for _ in range(2):
        up = os.path.dirname(up)
        if os.path.isdir(up):
            for f in os.listdir(up):
                if f.lower() in wanted and os.path.isfile(os.path.join(up, f)):
                    return os.path.join(up, f)
    return None


def find_audio_dir():
    """Thư mục chứa .wav + .txt annotation."""
    preferred = os.path.join(DATA_DIR, "audio_and_txt_files")
    if os.path.isdir(preferred) and glob.glob(os.path.join(preferred, "*.wav")):
        return preferred
    for root, _, files in os.walk(DATA_DIR):
        if any(f.lower().endswith(".wav") for f in files):
            return root
    return None


AUDIO_DIR = find_audio_dir()
if AUDIO_DIR is None:
    sys.exit(f"Không thấy file .wav nào trong {DATA_DIR}. Truyền đúng đường dẫn: "
             f"%run icbhi_deep_eda.py <DATA_DIR>")
print(f"[INFO] DATA_DIR={DATA_DIR} | AUDIO_DIR={AUDIO_DIR}")
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. LOAD & MERGE — mỗi dòng = 1 chu kỳ hô hấp
# ---------------------------------------------------------------------------
def parse_filename(stem):
    """vd: '101_1b1_Al_sc_Meditron' -> patient_id, rec_idx, location, mode(sc/mc), device
    Chú ý: trường thứ 4 (index 3) là CHẾ ĐỘ GHI sc/mc, trường thứ 5 (index 4) mới là THIẾT BỊ."""
    parts = stem.split("_")
    patient_id, rec_idx, loc, mode, device = parts[0], parts[1], parts[2], parts[3], parts[4]
    return patient_id, rec_idx, LOCATION_MAP.get(loc, loc), mode, device


def load_diagnosis():
    path = find_file("ICBHI_Challenge_diagnosis.txt", "patient_diagnosis.csv")
    if path is None:
        sys.exit("Thiếu file chẩn đoán (ICBHI_Challenge_diagnosis.txt hoặc patient_diagnosis.csv).")
    print(f"[INFO] Chẩn đoán: {path}")
    return pd.read_csv(path, sep=r"[\t,]", engine="python", header=None, usecols=[0, 1],
                       names=["patient_id", "diagnosis"], dtype=str)


def load_demographics():
    path = find_file("demographic_info.txt", "demographic_info.csv")
    cols = ["patient_id", "age", "sex", "adult_bmi", "child_weight", "child_height"]
    if path is None:
        print("[CẢNH BÁO] Không thấy demographic_info.txt: bỏ qua tuổi/giới tính.")
        return pd.DataFrame(columns=cols, dtype=str)
    print(f"[INFO] Nhân khẩu học: {path}")
    return pd.read_csv(path, sep=r"\s+", header=None, names=cols, dtype={"patient_id": str})


def load_split():
    path = find_file("ICBHI_challenge_train_test.txt")
    if path is None:
        print("[CẢNH BÁO] Không thấy ICBHI_challenge_train_test.txt (file này KHÔNG có trong bản Kaggle;")
        print("           tải từ trang ICBHI Challenge 2017). Bỏ qua các phân tích theo train/test chính thức.")
        return pd.DataFrame(columns=["stem", "split"])
    print(f"[INFO] Split chính thức: {path}")
    return pd.read_csv(path, sep=r"\s+", header=None, names=["stem", "split"])


def build_cycle_table():
    diag, demo, split = load_diagnosis(), load_demographics(), load_split()

    rows = []
    for txt_path in sorted(glob.glob(os.path.join(AUDIO_DIR, "*.txt"))):
        stem = os.path.splitext(os.path.basename(txt_path))[0]
        if not re.match(r"^\d+_\w+_\w+_\w+_\w+$", stem):
            continue          # bỏ qua .txt không phải annotation (diagnosis, demographic...)
        patient_id, rec_idx, location, mode, device = parse_filename(stem)
        cycles = pd.read_csv(txt_path, sep=r"\s+", header=None,
                             names=["start", "end", "crackle", "wheeze"])
        for c in cycles.itertuples(index=False):
            if c.crackle == 1 and c.wheeze == 1:
                label = "Both"
            elif c.crackle == 1:
                label = "Crackle"
            elif c.wheeze == 1:
                label = "Wheeze"
            else:
                label = "Normal"
            rows.append({"patient_id": patient_id, "stem": stem, "location": location,
                         "mode": mode, "device": device, "start": c.start, "end": c.end,
                         "duration": c.end - c.start, "label": label})

    if not rows:
        sys.exit(f"Không đọc được chu kỳ nào. Trong {AUDIO_DIR} cần có file annotation .txt "
                 f"đi kèm .wav (vd 101_1b1_Al_sc_Meditron.txt).")

    cycle_df = pd.DataFrame(rows)

    # --- kiểm tra an toàn: cột thiết bị phải đúng 4 thiết bị ---
    found = set(cycle_df.device.unique())
    if not found <= EXPECTED_DEVICES:
        sys.exit(f"[LỖI] Cột 'device' có giá trị lạ: {sorted(found)}. Cần là {sorted(EXPECTED_DEVICES)}. "
                 f"Nếu thấy 'sc'/'mc' nghĩa là đang đọc nhầm trường chế độ ghi: thiết bị là trường THỨ 5 "
                 f"của tên file (stem.split('_')[4]).")
    print(f"[OK] Thiết bị tìm thấy: {sorted(found)}")

    cycle_df = cycle_df.merge(diag, on="patient_id", how="left")
    cycle_df = cycle_df.merge(demo[["patient_id", "age", "sex"]], on="patient_id", how="left")
    cycle_df = cycle_df.merge(split, on="stem", how="left")
    return cycle_df


# ---------------------------------------------------------------------------
# 2. EDA CƠ BẢN
# ---------------------------------------------------------------------------
def basic_overview(df):
    print("\n=== 1. TỔNG QUAN ===")
    print(f"Số chu kỳ: {len(df)} | Số bệnh nhân: {df.patient_id.nunique()} "
          f"| Số recording: {df.stem.nunique()}")
    print("\nPhân bố nhãn:")
    print(df.label.value_counts())
    print("\nPhân bố train/test (cần file split chính thức):")
    print(df.split.value_counts() if df.split.notna().any() else "  (không có thông tin split)")


# ---------------------------------------------------------------------------
# 3. THIẾT BỊ x NHÃN
# ---------------------------------------------------------------------------
def device_bias_analysis(df):
    print("\n=== 2. PHÂN BỐ THEO THIẾT BỊ GHI ÂM (device bias) ===")
    ct = pd.crosstab(df.device, df.label)[CLASSES]
    print(ct)
    print("\nTỉ lệ nhãn trong mỗi thiết bị (%):")
    print((ct.div(ct.sum(axis=1), axis=0) * 100).round(1))
    print("\nTỉ lệ mỗi nhãn đến từ từng thiết bị (%):")
    print((ct.div(ct.sum(axis=0), axis=1) * 100).round(1))

    chi2, p, dof, _ = chi2_contingency(ct)
    n = ct.values.sum()
    cramers_v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
    print(f"\nChi-square={chi2:.2f}, p-value={p:.4g}, Cramer's V={cramers_v:.3f}")
    strength = "yếu" if cramers_v < 0.1 else ("yếu-vừa" if cramers_v < 0.3 else "mạnh")
    print(f"(Mức liên quan giữa thiết bị và nhãn: {strength} (V<0.1 yếu; 0.1-0.3 yếu-vừa; >0.3 mạnh).")
    print(" Các cycle cùng bệnh nhân không độc lập nên p-value quá lạc quan; hãy dựa vào Cramer's V.")
    print(" Đây chỉ là bằng chứng RỦI RO shortcut, chưa phải bằng chứng model đã học shortcut:")
    print(" thiết bị còn bị trộn với nhóm bệnh nhân, xem mục 9.)")

    ct_norm = ct.div(ct.sum(axis=1), axis=0)
    ax = ct_norm.plot(kind="bar", stacked=True, figsize=(7, 4), colormap="Set2")
    ax.set_ylabel("Tỉ lệ nhãn trong mỗi thiết bị")
    ax.set_title("Phân bố nhãn theo thiết bị ghi âm")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "device_vs_label.png"), dpi=150)
    plt.close()
    return ct, cramers_v


def location_analysis(df):
    print("\n=== 3. PHÂN BỐ THEO VỊ TRÍ ĐẶT ỐNG NGHE ===")
    ct = pd.crosstab(df.location, df.label)
    print(ct)
    ct.plot(kind="bar", stacked=True, figsize=(7, 4), colormap="Set3")
    plt.ylabel("Số chu kỳ")
    plt.title("Phân bố nhãn theo vị trí nghe")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "location_vs_label.png"), dpi=150)
    plt.close()


def diagnosis_demo_analysis(df):
    print("\n=== 4. CHẨN ĐOÁN & NHÂN KHẨU HỌC ===")
    print("Số chu kỳ theo chẩn đoán:")
    print(df.diagnosis.value_counts())
    print("\nSố bệnh nhân theo chẩn đoán:")
    print(df.drop_duplicates("patient_id").diagnosis.value_counts())
    print("\nChẩn đoán x Nhãn:")
    print(pd.crosstab(df.diagnosis, df.label))

    if not df.age.notna().any():
        print("Không có dữ liệu nhân khẩu học, bỏ qua biểu đồ tuổi/giới tính.")
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    df.drop_duplicates("patient_id").age.astype(float).hist(ax=axes[0], bins=10, color="#C61130")
    axes[0].set_title("Phân bố tuổi bệnh nhân")
    df.drop_duplicates("patient_id").sex.value_counts().plot(kind="bar", ax=axes[1], color="#C61130")
    axes[1].set_title("Phân bố giới tính bệnh nhân")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "demographics.png"), dpi=150)
    plt.close()


def patient_contribution_analysis(df):
    print("\n=== 5. ĐÓNG GÓP CHU KỲ THEO BỆNH NHÂN ===")
    counts = df.patient_id.value_counts()
    print(counts.describe())
    top5_share = counts.sort_values(ascending=False).head(5).sum() / len(df)
    print(f"5 bệnh nhân có nhiều chu kỳ nhất chiếm {top5_share:.1%} tổng số chu kỳ")

    plt.figure(figsize=(7, 4))
    sns.histplot(counts, bins=15, color="#C61130")
    plt.xlabel("Số chu kỳ / bệnh nhân")
    plt.title("Phân bố số chu kỳ theo từng bệnh nhân")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "cycles_per_patient.png"), dpi=150)
    plt.close()


def duration_analysis(df):
    print("\n=== 6. ĐỘ DÀI CHU KỲ THEO NHÃN ===")
    print(df.groupby("label").duration.describe())
    print("\nPhân vị độ dài (giây), toàn bộ cycle:")
    print(df.duration.quantile([.5, .75, .9, .95, .99]).round(2).to_string())
    print("\nTỉ lệ cycle có độ dài <= T giây (chọn T để pad/crop cố định):")
    for T in (2, 3, 4, 5, 6, 8):
        print(f"  T={T}s: {(df.duration <= T).mean():.1%}")
    print(f"Cycle quá ngắn (<0.5s): {(df.duration < 0.5).sum()}")

    plt.figure(figsize=(7, 4))
    sns.boxplot(data=df, x="label", y="duration", order=CLASSES, palette="Set2")
    plt.ylabel("Độ dài chu kỳ (giây)")
    plt.title("Phân bố độ dài chu kỳ theo nhãn")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "duration_vs_label.png"), dpi=150)
    plt.close()


def spectral_comparison(df, sr_target=4000, n_mels=64, max_per_class=30):
    try:
        import librosa
        import librosa.display
    except ImportError:
        print("\n[Bỏ qua phần phổ tần vì chưa cài librosa: pip install librosa soundfile]")
        return

    print("\n=== 7. SO SÁNH PHỔ TẦN TRUNG BÌNH GIỮA CÁC NHÃN ===")
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.5), sharey=True)
    for ax, label in zip(axes, CLASSES):
        sub = df[df.label == label].drop_duplicates("stem").head(max_per_class)
        specs = []
        for stem in sub.stem:
            wav_path = os.path.join(AUDIO_DIR, stem + ".wav")
            if not os.path.exists(wav_path):
                continue
            y, sr = librosa.load(wav_path, sr=sr_target)
            S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
            specs.append(librosa.power_to_db(S, ref=np.max))
        if not specs:
            continue
        min_t = min(s.shape[1] for s in specs)
        avg_spec = np.mean([s[:, :min_t] for s in specs], axis=0)
        librosa.display.specshow(avg_spec, sr=sr_target, x_axis="time", y_axis="mel", ax=ax, cmap="magma")
        ax.set_title(f"{label} (n={len(specs)})")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "avg_spectrogram_per_class.png"), dpi=150)
    plt.close()
    print(f"Đã lưu: {OUT_DIR}/avg_spectrogram_per_class.png")


# ---------------------------------------------------------------------------
# 9. KIỂM TRA TRAIN/TEST CHÍNH THỨC
# ---------------------------------------------------------------------------
def train_test_consistency(df):
    print("\n=== 8. KIỂM TRA LỆCH PHÂN BỐ TRAIN/TEST (official split) ===")
    if df.split.isna().all():
        print("Không có thông tin split chính thức, bỏ qua (tải ICBHI_challenge_train_test.txt rồi chạy lại).")
        return
    print("Số cycle: thiết bị x split")
    print(pd.crosstab(df.device, df.split, margins=True))
    print("\nSố cycle: nhãn x split")
    print(pd.crosstab(df.label, df.split, margins=True).loc[CLASSES + ["All"]])
    print("\nTỉ lệ nhãn theo split:")
    print(pd.crosstab(df.split, df.label, normalize="index").round(3))
    print("\nTỉ lệ thiết bị theo split:")
    print(pd.crosstab(df.split, df.device, normalize="index").round(3))
    print("\nSố bệnh nhân / số recording theo split:")
    print(df.groupby("split").agg(patients=("patient_id", "nunique"), recordings=("stem", "nunique")))


# ---------------------------------------------------------------------------
# 10. CHỒNG CHÉO BỆNH NHÂN – THIẾT BỊ
# ---------------------------------------------------------------------------
def patient_device_overlap(df):
    print("\n=== 9. CHỒNG CHÉO BỆNH NHÂN - THIẾT BỊ ===")
    dev_per_patient = df.groupby("patient_id").device.nunique()
    print("Số thiết bị khác nhau trên mỗi bệnh nhân (số bệnh nhân):")
    print(dev_per_patient.value_counts().sort_index())
    multi = dev_per_patient[dev_per_patient > 1]
    print(f"\nBệnh nhân xuất hiện trên >1 thiết bị: {len(multi)} / {len(dev_per_patient)}")
    if len(multi):
        print("Số chu kỳ của các bệnh nhân đó theo thiết bị:")
        print(df[df.patient_id.isin(multi.index)].groupby(["patient_id", "device"]).size().unstack(fill_value=0))
    else:
        print("-> Mỗi bệnh nhân chỉ có 1 thiết bị: không tách được ảnh hưởng thiết bị khỏi bệnh nhân.")

    print("\nSố bệnh nhân theo thiết bị:")
    print(df.groupby("device").patient_id.nunique())
    print("\nChẩn đoán (số bệnh nhân) theo thiết bị:")
    print(df.drop_duplicates(["patient_id", "device"]).groupby(["device", "diagnosis"]).size().unstack(fill_value=0))

    if df.split.notna().any():
        sp = df.groupby("patient_id").split.nunique()
        print(f"\nBệnh nhân nằm ở CẢ train và test (split chính thức): {(sp > 1).sum()}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    df.groupby("device").patient_id.nunique().plot(kind="bar", ax=axes[0], color="#C61130")
    axes[0].set_title("Số bệnh nhân theo thiết bị")
    dev_per_patient.value_counts().sort_index().plot(kind="bar", ax=axes[1], color="#C61130")
    axes[1].set_title("Số thiết bị trên mỗi bệnh nhân")
    axes[1].set_xlabel("số thiết bị")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "patient_device_overlap.png"), dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# 11. KHẢ THI CỦA LEAVE-ONE-DEVICE-OUT
# ---------------------------------------------------------------------------
def lodo_feasibility(df):
    print("\n=== 10. KHẢ THI CỦA LEAVE-ONE-DEVICE-OUT ===")
    rows = []
    for dev in sorted(df.device.unique()):
        test, train = df[df.device == dev], df[df.device != dev]
        overlap = set(test.patient_id) & set(train.patient_id)
        train_clean = train[~train.patient_id.isin(overlap)]       # loại bệnh nhân nằm ở cả 2 phía
        cnt_te = test.label.value_counts().reindex(CLASSES, fill_value=0)
        cnt_tr = train_clean.label.value_counts().reindex(CLASSES, fill_value=0)
        rows.append({
            "held_out": dev,
            "test_cycles": len(test), "test_share_%": round(100 * len(test) / len(df), 1),
            "test_patients": test.patient_id.nunique(),
            **{f"test_{c}": int(cnt_te[c]) for c in CLASSES},
            "train_cycles_raw": len(train),
            "patients_in_both": len(overlap),
            "train_cycles_clean": len(train_clean),
            "cycles_dropped": len(train) - len(train_clean),
            **{f"train_{c}": int(cnt_tr[c]) for c in CLASSES},
            "missing_classes_in_test": ",".join(c for c in CLASSES if cnt_te[c] == 0) or "-",
        })
    out = pd.DataFrame(rows).set_index("held_out")
    print(out.T.to_string())
    out.to_csv(os.path.join(OUT_DIR, "lodo_feasibility.csv"))
    print("\nĐọc kết quả:")
    print(" - patients_in_both > 0: fold chưa patient-disjoint -> dùng train_cycles_clean (đã loại các bệnh nhân đó).")
    print(" - train_Crackle/train_Wheeze rất nhỏ: fold đó thiếu lớp ở TRAIN, điểm tụt có thể do thiếu lớp chứ không chỉ do thiết bị.")
    print(" - train_cycles nhỏ: cần đối chứng cùng kích thước train.")
    print(" - Mốc tham chiếu: model luôn đoán Normal có Sp=100, Se=0 => ICBHI Score = 50.")
    return out


# ---------------------------------------------------------------------------
# 12. PHỔ TRUNG BÌNH THEO THIẾT BỊ + DEVICE PROBE (kèm đối chứng)
# ---------------------------------------------------------------------------
def _probe(X, y, groups, name):
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import balanced_accuracy_score
    n_splits = min(5, len(set(groups)))
    if n_splits < 2 or len(set(y)) < 2:
        print(f"  {name}: không đủ bệnh nhân/thiết bị")
        return None
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    pred = cross_val_predict(clf, X, y, groups=groups, cv=GroupKFold(n_splits=n_splits))
    bal = balanced_accuracy_score(y, pred)
    print(f"  {name}: balanced acc = {bal:.3f} (ngẫu nhiên = {1 / len(set(y)):.3f}, n={len(y)})")
    return bal


def device_mean_spectrum(df, sr_target=4000, max_rec_per_device=40, fmax=2000, seed=0):
    try:
        import librosa
        from scipy.signal import welch
    except ImportError:
        print("\n[Bỏ qua phổ theo thiết bị vì thiếu librosa/scipy]")
        return

    print("\n=== 11. PHỔ TRUNG BÌNH THEO THIẾT BỊ ===")
    cycles_by_stem = {k: g for k, g in df.groupby("stem")}
    store, feats = {}, []          # feats: (device, patient, label, spectrum_dB)
    freqs = None
    for dev in sorted(df.device.unique()):
        stems = df[df.device == dev].stem.drop_duplicates()
        stems = stems.sample(min(len(stems), max_rec_per_device), random_state=seed)
        for stem in stems:
            wav = os.path.join(AUDIO_DIR, stem + ".wav")
            if not os.path.exists(wav):
                continue
            y, _ = librosa.load(wav, sr=sr_target)
            for c in cycles_by_stem[stem].itertuples(index=False):
                seg = y[int(c.start * sr_target): int(c.end * sr_target)]
                if len(seg) < 256:
                    continue
                f, p = welch(seg, fs=sr_target, nperseg=256)
                keep = f <= fmax
                f, p = f[keep], p[keep]
                freqs = f
                p_db = 10 * np.log10(p / (p.sum() + 1e-12) + 1e-12)   # chuẩn hoá công suất => so sánh DẠNG phổ
                store.setdefault((dev, c.label), []).append(p_db)
                feats.append((dev, c.patient_id, c.label, p_db))
    if freqs is None or not feats:
        print("Không đọc được file .wav nào, bỏ qua.")
        return
    print("(Phổ tính trên tín hiệu đã resample về %d Hz, chuẩn hoá công suất theo từng cycle;" % sr_target)
    print(" nghĩa là khác biệt còn lại giữa các thiết bị là SAU resample + chuẩn hoá công suất.)")

    devices = sorted(df.device.unique())
    colors = dict(zip(devices, sns.color_palette("Set1", len(devices))))
    fig, axes = plt.subplots(1, 5, figsize=(20, 3.8), sharey=True)
    panels = [("Tất cả lớp", None)] + [(c, c) for c in CLASSES]
    mean_curves = {}
    for ax, (title, lab) in zip(axes, panels):
        for dev in devices:
            arrs = [a for (d, l), v in store.items() if d == dev and (lab is None or l == lab) for a in v]
            if not arrs:
                continue
            A = np.vstack(arrs)
            m = A.mean(axis=0)
            if lab is None:
                mean_curves[dev] = m
            ax.plot(freqs, m, label=f"{dev} (n={len(A)})", color=colors[dev])
            ax.fill_between(freqs, np.percentile(A, 25, axis=0), np.percentile(A, 75, axis=0),
                            color=colors[dev], alpha=0.12)
        ax.set_title(title)
        ax.set_xlabel("Tần số (Hz)")
    axes[0].set_ylabel("Công suất chuẩn hoá (dB)")
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "mean_spectrum_per_device.png"), dpi=150)
    plt.close()
    print(f"Đã lưu: {OUT_DIR}/mean_spectrum_per_device.png")

    if len(mean_curves) > 1:
        names = list(mean_curves)
        dist = pd.DataFrame(
            [[np.abs(mean_curves[a] - mean_curves[b]).mean() for b in names] for a in names],
            index=names, columns=names)
        print("\nKhác biệt trung bình giữa các phổ trung bình thiết bị (|dB|, càng lớn càng khác):")
        print(dist.round(2))
        dist.to_csv(os.path.join(OUT_DIR, "device_spectrum_distance.csv"))

    # --- device probe + đối chứng ---
    try:
        import sklearn  # noqa: F401
    except ImportError:
        print("\n[Bỏ qua device probe vì thiếu scikit-learn]")
        return
    X = np.vstack([f[3] for f in feats])
    yd = np.array([f[0] for f in feats])
    groups = np.array([f[1] for f in feats])
    labs = np.array([f[2] for f in feats])
    print("\nDEVICE PROBE (đoán thiết bị từ phổ, CV theo bệnh nhân):")
    _probe(X, yd, groups, "Tất cả cycle, 4 thiết bị")
    m = labs == "Normal"
    _probe(X[m], yd[m], groups[m], "Chỉ lớp Normal (loại ảnh hưởng của nhãn)")
    print("  Từng cặp thiết bị (đối chứng; cặp nào cùng nhóm bệnh thì càng đáng tin là hiệu ứng thiết bị):")
    for a, b in itertools.combinations(devices, 2):
        m = np.isin(yd, [a, b])
        _probe(X[m], yd[m], groups[m], f"    {a} vs {b}")
    print("  Lưu ý: gần như mỗi bệnh nhân chỉ có 1 thiết bị và thiết bị còn gắn với nhóm bệnh (mục 9),")
    print("  nên probe không tách hoàn toàn thiết bị khỏi nhóm bệnh nhân.")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    df = build_cycle_table()
    basic_overview(df)
    device_bias_analysis(df)
    location_analysis(df)
    diagnosis_demo_analysis(df)
    patient_contribution_analysis(df)
    duration_analysis(df)
    spectral_comparison(df)
    train_test_consistency(df)
    patient_device_overlap(df)
    lodo_feasibility(df)
    device_mean_spectrum(df)

    print(f"\nTất cả biểu đồ/CSV đã lưu trong: {OUT_DIR}/")
    print("(Colab: chạy !cp -r eda_outputs /content/drive/MyDrive/ trước khi tắt phiên để không mất kết quả.)")
