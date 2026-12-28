"""Phần dùng chung: cấu hình, dữ liệu, chia tập, phân vùng, trộn ảnh, mô hình.

Tách từ notebook `N06_pipeline.ipynb`; công thức và siêu tham số giữ nguyên.
Nhãn F0-F3 là mức độ theo đánh giá hình ảnh, KHÔNG phải METAVIR từ sinh thiết.
"""
import os
import random
import re

import albumentations as A
import cv2
import nibabel as nib
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, train_test_split
from torch.utils.data import Dataset
from tqdm import tqdm

CLASSES = ["F0", "F1", "F2", "F3"]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class CFG:
    IMG_SIZE, NUM_CLASSES, SEED, N_SPLITS = 224, 4, 42, 5
    TEST_FRAC = 0.2          # bệnh nhân tách riêng làm tập test
    ALPHA = 0.7              # ảnh_vào = ALPHA*mask*255 + (1-ALPHA)*ảnh
    FUSION_MODE = "shape"    # "shape" (bản mới) | "liver": ALPHA*(ảnh*mask) + (1-ALPHA)*ảnh (bản cũ)
    MIN_LIVER = 0.005        # lát được giữ khi gan >= 0,5% diện tích (theo mask thật)
    # Giai đoạn 1: U-Net
    SEG_EPOCHS, SEG_PATIENCE, SEG_BATCH, SEG_LR = 30, 7, 16, 2e-4
    # Giai đoạn 2: phân loại
    BATCH_SIZE, GRAD_ACCUM_STEPS = 16, 2
    LR_DENSENET_LAST, LR_VIT_LAST, LR_HEAD, MIN_LR = 8e-6, 5e-6, 5e-5, 1e-8
    EPOCHS, PATIENCE, PHASE1_EPOCHS = 50, 15, 15
    WEIGHT_DECAY, GRAD_CLIP = 2e-2, 0.3
    DROPOUT_FUSION, DROPOUT_FC = 0.5, 0.4
    LABEL_SMOOTHING, ORDINAL_LAMBDA = 0.10, 0.3
    PRETRAINED = True
    NUM_WORKERS = 2
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def seed_everything(seed=CFG.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ───────────────────────── Dữ liệu ─────────────────────────
EXTS = (".nii", ".nii.gz")
MASK_RE = re.compile(r"(masks?|labels?|segmentations?|seg|gt)(?=$|[_\-./]|tr|ts)", re.I)
IMAGE_RE = re.compile(r"(images?|imgs?|volumes?)(?=$|[_\-./]|tr|ts)", re.I)


def _stem(f):
    return re.sub(r"\.(nii\.gz|nii)$", "", f, flags=re.I)


def find_pairs(root):
    """Ghép (ảnh, mask) theo tên thư mục images/masks; bỏ T1W và bản 2D trùng."""
    imgs, masks = {}, {}
    for r, _, fs in os.walk(root):
        for f in fs:
            if not f.lower().endswith(EXTS):
                continue
            path = os.path.join(r, f)
            parts = os.path.relpath(path, root).split(os.sep)
            is_mask = next((bool(MASK_RE.search(p)) and not IMAGE_RE.search(p) for p in reversed(parts[:-1])
                            if MASK_RE.search(p) or IMAGE_RE.search(p)), False)
            norm = [IMAGE_RE.sub("#", MASK_RE.sub("#", p)) for p in parts[:-1]]
            stem = re.sub(r"[_\-](mask|label|seg|gt)$", "", _stem(parts[-1]), flags=re.I)
            (masks if is_mask else imgs)["/".join(norm + [stem]).lower()] = path
    keys = [k for k in sorted(set(imgs) & set(masks)) if not re.search(r"(?<![a-z])t1(?![0-9])", k)]
    if any("t2_3d" in k for k in keys):
        keys = [k for k in keys if "t2_2d" not in k]
    return [(k, imgs[k], masks[k]) for k in keys]


def patient_number(path, root):
    parts = os.path.relpath(path, root).split(os.sep)
    for p in reversed(parts[:-1]):
        if p.isdigit():
            return int(p)
    nums = re.findall(r"\d+", re.sub(r"(?i)t[12]w?(?![a-z])", "", _stem(parts[-1])))
    return int(nums[0]) if nums else None


def load_cases(data_dir):
    """data_dir gồm cirr/, healthy/, T2_age_gender_evaluation.csv, Healthy_demographics.csv.
    Trả về pairs (cho phân vùng) và cases = (mã BN, nhãn, ảnh, mask) (cho phân loại)."""
    def read(name):
        d = pd.read_csv(os.path.join(data_dir, name), encoding="utf-8-sig")
        d.columns = [c.strip() for c in d.columns]
        return d
    c, h = read("T2_age_gender_evaluation.csv"), read("Healthy_demographics.csv")
    c_label = dict(zip(c["Patient ID"].astype(int), c["Radiological Evaluation"].astype(int)))
    h_label = {int(i): 0 for i in h["ID"]}
    pairs, cases = [], []
    for tag, sub, table in [("C", "cirr", c_label), ("H", "healthy", h_label)]:
        root = os.path.join(data_dir, sub)
        found = find_pairs(root)
        assert found, f"Không ghép được ảnh và mask trong {root}"
        pairs += [(f"{tag}/{k}", i, m) for k, i, m in found]
        hit = [(patient_number(i, root), i, m) for _, i, m in found]
        cases += [(f"{tag}{n}", table[n], i, m) for n, i, m in hit if n in table]
        print(f"[{tag}] {len(found)} cặp ảnh/mask | khớp {sum(n in table for n, _, _ in hit)}/{len(table)} ID")
    return pairs, cases


def read_volume(img_path, msk_path):
    vol = nib.as_closest_canonical(nib.load(img_path)).get_fdata(dtype=np.float32)
    msk = nib.as_closest_canonical(nib.load(msk_path)).get_fdata()
    if vol.shape != msk.shape:
        print("  Bỏ qua (lệch kích thước):", img_path)
        return None
    lo, hi = np.percentile(vol, (0.5, 99.5))
    return (np.clip((vol - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8), msk


def export_slices(cases, out):
    """Cắt lát axial, giữ lát có gan >= MIN_LIVER. LƯU Ý: việc chọn lát dùng mask thật."""
    rows = []
    for c in CLASSES:
        os.makedirs(f"{out}/{c}", exist_ok=True)
    for pid, label, img, msk in tqdm(cases, desc="Cắt lát"):
        r = read_volume(img, msk)
        if r is None:
            continue
        vol, m = r
        for z in range(vol.shape[2]):
            if (m[..., z] > 0).mean() >= CFG.MIN_LIVER:
                p = f"{out}/F{label}/patient_{pid}_Slice{z:03d}.png"
                cv2.imwrite(p, np.ascontiguousarray(np.rot90(vol[..., z])))
                rows.append((p, label, pid))
    return index_slices(out)


def index_slices(out):
    """Lập bảng lát. Thứ tự dòng giống notebook, vì cách chia fold phụ thuộc vào nó."""
    pat = re.compile(r"patient_([CH]\d+)_Slice(\d+)\.png")
    rows = []
    for lab, c in enumerate(CLASSES):
        by_pid = {}
        for f in sorted(os.listdir(f"{out}/{c}")):
            m = pat.match(f)
            if m:
                by_pid.setdefault(m[1], []).append((int(m[2]), f"{out}/{c}/{f}"))
        for pid, sl in by_pid.items():
            rows += [(p, lab, pid) for _, p in sorted(sl)]
    df = pd.DataFrame(rows, columns=["image_path", "diagnosis", "patient_id"])
    return df.sample(frac=1, random_state=CFG.SEED).reset_index(drop=True)


def split_data(df_all):
    """Tách tập test theo bệnh nhân TRƯỚC khi huấn luyện, rồi chia 5-fold phần còn lại."""
    pat = df_all.groupby("patient_id")["diagnosis"].first().sort_index()
    _, test_p = train_test_split(pat.index.values, test_size=CFG.TEST_FRAC,
                                 stratify=pat.values, random_state=CFG.SEED)
    test_p = set(test_p)
    is_test = df_all["patient_id"].isin(test_p)
    df_test, dev = df_all[is_test].reset_index(drop=True), df_all[~is_test].reset_index(drop=True)
    assert set(dev.patient_id).isdisjoint(df_test.patient_id), "Trùng bệnh nhân giữa dev và test"
    sgkf = StratifiedGroupKFold(n_splits=CFG.N_SPLITS, shuffle=True, random_state=CFG.SEED)
    splits = list(sgkf.split(dev, dev["diagnosis"], groups=dev["patient_id"]))
    for tr, va in splits:
        assert set(dev.iloc[tr].patient_id).isdisjoint(dev.iloc[va].patient_id), "Trùng bệnh nhân trong fold"
    print(f"Dev {dev.patient_id.nunique()} BN / {len(dev)} lát | Test {df_test.patient_id.nunique()} BN / {len(df_test)} lát")
    return dev, df_test, splits


# ───────────────────────── Tiền xử lý, phân vùng, trộn ảnh ─────────────────────────
def preprocess(gray):
    """Median 3x3 rồi CLAHE trên kênh L."""
    img = cv2.medianBlur(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), 3)
    l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_RGB2LAB))
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)


plain_tfms = A.Compose([A.Resize(CFG.IMG_SIZE, CFG.IMG_SIZE), A.Normalize(mean=MEAN, std=STD), ToTensorV2()])


def seg_data_and_split(pairs, cases, test_patients):
    """Lát cho U-Net. Bệnh nhân test của phân loại chỉ nằm trong tập test của U-Net."""
    S, data = CFG.IMG_SIZE, []
    for key, img, msk in tqdm(pairs, desc="Đọc dữ liệu phân vùng"):
        r = read_volume(img, msk)
        if r is None:
            continue
        vol, m3 = r
        rng = np.random.default_rng(CFG.SEED)
        for z in range(vol.shape[2]):
            m = (m3[..., z] > 0).astype(np.uint8)
            if m.sum() == 0 and rng.random() > 0.25:   # chỉ giữ một phần lát không có gan
                continue
            g = cv2.resize(preprocess(np.ascontiguousarray(np.rot90(vol[..., z]))), (S, S))[..., 0]
            m = cv2.resize(np.ascontiguousarray(np.rot90(m)), (S, S), interpolation=cv2.INTER_NEAREST)
            data.append((key, g, m))
    groups, idx = np.array([d[0] for d in data]), np.arange(len(data))
    test_paths = {c[2] for c in cases if c[0] in test_patients}
    is_test = np.isin(groups, [p[0] for p in pairs if p[1] in test_paths])
    te, dev = idx[is_test], idx[~is_test]
    a, b = next(GroupShuffleSplit(1, test_size=0.1, random_state=CFG.SEED).split(dev, groups=groups[dev]))
    parts = {"train": dev[a], "val": dev[b], "test": te}
    sets = {k: set(groups[v]) for k, v in parts.items()}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])
    for k, v in parts.items():
        print(f"  U-Net {k:5s}: {len(v):6d} lát | {len(sets[k]):3d} BN")
    return data, parts


def build_segmenter():
    return smp.Unet("resnet34", encoder_weights="imagenet" if CFG.PRETRAINED else None,
                    in_channels=3, classes=1).to(CFG.DEVICE)


def clean_mask(prob):
    """Giữ vùng liên thông >= 20% vùng lớn nhất, giãn nở 5x5."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((prob > 0.5).astype(np.uint8), 8)
    if n <= 1:
        return np.zeros_like(prob)
    areas = st[1:, cv2.CC_STAT_AREA]
    keep = 1 + np.where(areas >= 0.2 * areas.max())[0]
    return prob * cv2.dilate(np.isin(lab, keep).astype(np.uint8), np.ones((5, 5), np.uint8))


def fuse(base, mask):
    """base: RGB uint8, mask: xác suất gan 0-1. Trả về ảnh đưa vào bộ phân loại."""
    a, m = CFG.ALPHA, mask[..., None]
    if CFG.FUSION_MODE == "shape":
        out = a * (m * 255.0) + (1 - a) * base
    elif (mask > 0.5).mean() < CFG.MIN_LIVER:
        return base.copy()
    else:
        out = a * (base.astype(np.float32) * m) + (1 - a) * base
    return np.clip(out, 0, 255).astype(np.uint8)


@torch.no_grad()
def fuse_all(df, segmenter, out):
    """Phân vùng + trộn mọi lát, lưu ra đĩa, thêm cột fused_path."""
    os.makedirs(out, exist_ok=True)
    segmenter.eval()
    paths, empty = [], 0
    for p in tqdm(df["image_path"], desc="Phân vùng + trộn"):
        base = cv2.resize(preprocess(cv2.imread(p, cv2.IMREAD_GRAYSCALE)), (CFG.IMG_SIZE, CFG.IMG_SIZE))
        x = plain_tfms(image=base)["image"].unsqueeze(0).to(CFG.DEVICE)
        mask = clean_mask(torch.sigmoid(segmenter(x))[0, 0].cpu().numpy())
        empty += int((mask > 0.5).mean() < CFG.MIN_LIVER)
        q = os.path.join(out, f"{os.path.basename(os.path.dirname(p))}_{os.path.basename(p)}")
        cv2.imwrite(q, cv2.cvtColor(fuse(base, mask), cv2.COLOR_RGB2BGR))
        paths.append(q)
    print(f"Xong {len(df)} lát; không thấy gan ở {empty} lát ({empty / len(df):.1%})")
    return df.assign(fused_path=paths)


class LiverDataset(Dataset):
    def __init__(self, df, transform):
        self.paths, self.y, self.t = df["fused_path"].tolist(), df["diagnosis"].tolist(), transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = cv2.imread(self.paths[i])
        assert img is not None, f"Không đọc được {self.paths[i]}"
        return self.t(image=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))["image"], torch.tensor(self.y[i])


# ───────────────────────── Mô hình phân loại ─────────────────────────
class Classifier(nn.Module):
    """kind = "hybrid" (DenseNet-121 + ViT-B/16) | "densenet" | "vit" (hai loại sau dùng cho ablation)."""

    def __init__(self, kind="hybrid"):
        super().__init__()
        self.cnn = self.vit = None
        dim = 0
        if kind in ("hybrid", "densenet"):
            self.cnn = timm.create_model("densenet121", pretrained=CFG.PRETRAINED, num_classes=0, global_pool="avg")
            dim += self.cnn.num_features
        if kind in ("hybrid", "vit"):
            self.vit = timm.create_model("vit_base_patch16_224", pretrained=CFG.PRETRAINED,
                                         num_classes=0, drop_path_rate=0.1)
            dim += self.vit.num_features
        layers, sizes = [nn.BatchNorm1d(dim), nn.Dropout(CFG.DROPOUT_FUSION)], [512, 128] if kind == "hybrid" else [256]
        for s in sizes:
            layers += [nn.Linear(dim, s), nn.GELU(), nn.Dropout(CFG.DROPOUT_FC)]
            dim = s
        self.fusion_head = nn.Sequential(*layers, nn.Linear(dim, CFG.NUM_CLASSES))

    def forward(self, x):
        return self.fusion_head(torch.cat([m(x) for m in (self.cnn, self.vit) if m is not None], dim=1))

    def last_blocks(self):
        """(tham số, learning rate) của các khối cuối được mở ở pha 2."""
        g = []
        if self.cnn is not None:
            f = self.cnn.features
            g.append(([*f.denseblock4.parameters(), *f.norm5.parameters()], CFG.LR_DENSENET_LAST))
        if self.vit is not None:
            ps = [p for b in self.vit.blocks[-3:] for p in b.parameters()] + list(self.vit.norm.parameters())
            g.append((ps, CFG.LR_VIT_LAST))
        return g

    def optimizer(self, phase):
        for m in (self.cnn, self.vit):
            if m is not None:
                m.requires_grad_(False)
        groups = []
        if phase == 2:
            for ps, lr in self.last_blocks():
                for p in ps:
                    p.requires_grad = True
                groups.append({"params": ps, "lr": lr})
        groups.append({"params": list(self.fusion_head.parameters()), "lr": CFG.LR_HEAD})
        return torch.optim.AdamW(groups, weight_decay=CFG.WEIGHT_DECAY)


class OrdinalCrossEntropyLoss(nn.Module):
    """CE có trọng số + label smoothing + 0,3 * (mức kỳ vọng - mức thật)^2."""

    def __init__(self, class_weights):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=CFG.LABEL_SMOOTHING)

    def forward(self, logits, y):
        k = torch.arange(CFG.NUM_CLASSES, dtype=torch.float32, device=logits.device)
        expected = (F.softmax(logits, dim=1) * k).sum(1)
        return self.ce(logits, y) + CFG.ORDINAL_LAMBDA * F.mse_loss(expected, y.float())


def class_weights(df):
    """Nghịch tần suất, riêng F2 nhân đôi, chuẩn hóa về trung bình 1. Tính trên toàn tập dev như notebook."""
    n = df["diagnosis"].value_counts().reindex(range(CFG.NUM_CLASSES)).to_numpy(dtype=np.float32)
    w = n.sum() / (CFG.NUM_CLASSES * n)
    w[2] *= 2.0
    return torch.tensor(w / w.mean(), dtype=torch.float32).to(CFG.DEVICE)
