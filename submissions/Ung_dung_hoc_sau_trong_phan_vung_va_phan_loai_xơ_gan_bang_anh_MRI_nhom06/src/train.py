"""Huấn luyện U-Net và bộ phân loại 5-fold. Cần GPU.

    python src/train.py --data-dir data --work-dir work
    python src/train.py --data-dir data --model densenet     # ablation: chỉ DenseNet-121
    python src/train.py --data-dir data --model vit          # ablation: chỉ ViT-B/16

Tập test (20% bệnh nhân) được tách trước và KHÔNG được dùng ở đây.
LƯU Ý: checkpoint được chọn theo QWK trên chính fold validation, và U-Net học trên một phần
bệnh nhân của các fold đó, nên kết quả OOF có thể lạc quan. Chỉ kết quả test là tách khỏi hai bước này.
"""
import argparse
import json
import os

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import accuracy_score, cohen_kappa_score
from torch.utils.data import DataLoader, Dataset

import common as C
from common import CFG

seg_train_tfms = A.Compose([
    A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5),
    A.Affine(scale=(0.85, 1.15), translate_percent=(-0.06, 0.06), rotate=(-15, 15), p=0.7),
    A.RandomBrightnessContrast(0.2, 0.2, p=0.5), A.RandomGamma(gamma_limit=(80, 120), p=0.3),
    A.GaussianBlur(blur_limit=(3, 5), p=0.2), A.Normalize(mean=C.MEAN, std=C.STD), ToTensorV2()])

train_tfms = A.Compose([
    A.Resize(CFG.IMG_SIZE, CFG.IMG_SIZE),
    A.Rotate(limit=10, border_mode=cv2.BORDER_REFLECT_101, p=0.6),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.08, rotate_limit=8,
                       border_mode=cv2.BORDER_REFLECT_101, p=0.5),
    A.GaussNoise(std_range=(20 ** 0.5 / 255, 80 ** 0.5 / 255), p=0.5),
    A.GaussianBlur(blur_limit=(3, 5), p=0.3), A.ElasticTransform(alpha=1, sigma=50, p=0.3),
    A.CoarseDropout(num_holes_range=(1, 8), hole_height_range=(8, CFG.IMG_SIZE // 10),
                    hole_width_range=(8, CFG.IMG_SIZE // 10), fill=0, p=0.5),
    A.RandomGamma(gamma_limit=(90, 110), p=0.3), A.Normalize(mean=C.MEAN, std=C.STD), ToTensorV2()])


class SegDataset(Dataset):
    def __init__(self, data, ids, tfm):
        self.data, self.ids, self.tfm = data, ids, tfm

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        _, g, m = self.data[self.ids[i]]
        o = self.tfm(image=cv2.cvtColor(g, cv2.COLOR_GRAY2RGB), mask=m)
        return o["image"], o["mask"].float().unsqueeze(0)


def amp():
    return torch.autocast("cuda", enabled=CFG.DEVICE == "cuda")


def seg_loss(logits, y):
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return F.binary_cross_entropy_with_logits(logits, y) + dice


@torch.no_grad()
def dice_score(model, loader):
    """Dice gộp trên toàn bộ điểm ảnh của tập."""
    model.eval()
    inter = total = 0.0
    for x, y in loader:
        p = (torch.sigmoid(model(x.to(CFG.DEVICE))) > 0.5).float().cpu()
        inter += (p * y).sum().item()
        total += (p.sum() + y.sum()).item()
    return 2 * inter / max(total, 1)


def train_unet(data, parts, ckpt):
    def loader(name, tfm, train=False):
        return DataLoader(SegDataset(data, parts[name], tfm), batch_size=CFG.SEG_BATCH, shuffle=train,
                          drop_last=train and len(parts[name]) > CFG.SEG_BATCH, num_workers=CFG.NUM_WORKERS)
    tr, va, te = loader("train", seg_train_tfms, True), loader("val", C.plain_tfms), loader("test", C.plain_tfms)
    model = C.build_segmenter()
    if not os.path.exists(ckpt):
        opt = torch.optim.AdamW(model.parameters(), lr=CFG.SEG_LR, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG.SEG_EPOCHS)
        scaler = torch.amp.GradScaler("cuda", enabled=CFG.DEVICE == "cuda")
        best, wait = -1.0, 0
        for ep in range(CFG.SEG_EPOCHS):
            model.train()
            for x, y in tr:
                x, y = x.to(CFG.DEVICE), y.to(CFG.DEVICE)
                opt.zero_grad()
                with amp():
                    out = model(x)
                scaler.scale(seg_loss(out.float(), y)).backward()
                scaler.step(opt)
                scaler.update()
            sch.step()
            d = dice_score(model, va)
            print(f"  U-Net E{ep + 1:02d} val_dice={d:.4f}")
            if d > best:
                best, wait = d, 0
                torch.save(model.state_dict(), ckpt)
            else:
                wait += 1
                if wait >= CFG.SEG_PATIENCE:
                    break
    model.load_state_dict(torch.load(ckpt, map_location=CFG.DEVICE))
    d = dice_score(model, te)
    print(f"Dice test phân vùng: {d:.4f}")
    return model, d


def train_fold(kind, tr_df, va_df, weights, ckpt):
    def loader(df, tfm, train):
        return DataLoader(C.LiverDataset(df, tfm), batch_size=CFG.BATCH_SIZE, shuffle=train, drop_last=train,
                          num_workers=CFG.NUM_WORKERS, pin_memory=CFG.DEVICE == "cuda")
    tr, va = loader(tr_df, train_tfms, True), loader(va_df, C.plain_tfms, False)
    model = C.Classifier(kind).to(CFG.DEVICE)
    crit = C.OrdinalCrossEntropyLoss(weights)
    scaler = torch.amp.GradScaler("cuda", enabled=CFG.DEVICE == "cuda")
    best, wait, hist = {"qwk": -1.0}, 0, []
    for ep in range(CFG.EPOCHS):
        if ep in (0, CFG.PHASE1_EPOCHS):     # pha 1: chỉ phần đầu; pha 2: thêm các khối cuối
            opt = model.optimizer(1 if ep == 0 else 2)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(CFG.EPOCHS - ep, 10), eta_min=CFG.MIN_LR)
        model.train()
        opt.zero_grad()
        run = n = 0
        for step, (x, y) in enumerate(tr):
            x, y = x.to(CFG.DEVICE), y.to(CFG.DEVICE)
            with amp():
                loss = crit(model(x), y)
            scaler.scale(loss / CFG.GRAD_ACCUM_STEPS).backward()
            if (step + 1) % CFG.GRAD_ACCUM_STEPS == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), CFG.GRAD_CLIP)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
            run += loss.item() * len(y)
            n += len(y)
        model.eval()
        ys, ps = [], []
        with torch.no_grad(), amp():
            for x, y in va:
                ps += model(x.to(CFG.DEVICE)).argmax(1).cpu().tolist()
                ys += y.tolist()
        sch.step()
        qwk, acc = cohen_kappa_score(ys, ps, weights="quadratic"), accuracy_score(ys, ps)
        hist.append({"epoch": ep + 1, "train_loss": run / max(n, 1), "val_qwk": qwk, "val_acc": acc})
        print(f"  E{ep + 1:02d} loss={run / max(n, 1):.3f} val_acc={acc:.3f} QWK={qwk:.4f}")
        if qwk > best["qwk"]:
            best, wait = {"qwk": qwk, "acc": acc, "epoch": ep + 1}, 0
            torch.save(model.state_dict(), ckpt)
        else:
            wait += 1
            if wait >= CFG.PATIENCE:
                break
    return {**best, "history": hist}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--work-dir", default="work", help="ảnh trung gian, checkpoint (không commit)")
    ap.add_argument("--model", default="hybrid", choices=["hybrid", "densenet", "vit"])
    ap.add_argument("--fusion", default=CFG.FUSION_MODE, choices=["shape", "liver"])
    ap.add_argument("--alpha", type=float, default=CFG.ALPHA, help="0 = không dùng phân vùng")
    ap.add_argument("--smoke-test", action="store_true", help="2 epoch, không trọng số ImageNet; số liệu vô nghĩa")
    a = ap.parse_args()
    CFG.FUSION_MODE, CFG.ALPHA = a.fusion, a.alpha
    if a.smoke_test:
        CFG.EPOCHS, CFG.PHASE1_EPOCHS, CFG.SEG_EPOCHS, CFG.PRETRAINED, CFG.NUM_WORKERS = 2, 1, 1, False, 0
    elif CFG.DEVICE != "cuda":
        raise SystemExit("Cần GPU. Dùng --smoke-test nếu chỉ muốn kiểm tra code.")
    C.seed_everything()
    run = os.path.join(a.work_dir, f"alpha{a.alpha}_{a.fusion}")
    os.makedirs(run, exist_ok=True)

    pairs, cases = C.load_cases(a.data_dir)
    df_all = C.export_slices(cases, os.path.join(a.work_dir, "slices"))
    dev, test, splits = C.split_data(df_all)
    data, parts = C.seg_data_and_split(pairs, cases, set(test.patient_id))
    unet, dice = train_unet(data, parts, os.path.join(a.work_dir, "liver_unet_best.pth"))
    del data
    df_all = C.fuse_all(df_all, unet, os.path.join(run, "fused"))
    dev, test, splits = C.split_data(df_all)          # cùng cách chia, nay có fused_path
    dev["fold"] = -1
    for f, (_, va) in enumerate(splits):
        dev.loc[va, "fold"] = f + 1
    test["fold"] = 0                                   # 0 = tập test
    dev.to_csv(os.path.join(run, "dev.csv"), index=False)
    test.to_csv(os.path.join(run, "test.csv"), index=False)

    w, log = C.class_weights(dev), {"dice_test": dice, "config": vars(a), "folds": []}
    for f, (tr, va) in enumerate(splits, 1):
        ckpt, state = (os.path.join(run, f"{a.model}_fold{f}{s}") for s in ("_best.pth", "_log.json"))
        if not (os.path.exists(ckpt) and os.path.exists(state)):
            print(f"--- [{a.model}] Fold {f}/{CFG.N_SPLITS} ---")
            r = train_fold(a.model, dev.iloc[tr], dev.iloc[va], w, ckpt)
            with open(state, "w") as h:
                json.dump(r, h, indent=1)
        with open(state) as h:
            r = json.load(h)
        log["folds"].append({"fold": f, **{k: r[k] for k in ("qwk", "acc", "epoch")}})
    with open(os.path.join(run, f"{a.model}_train_log.json"), "w") as h:
        json.dump(log, h, indent=1)
    q = np.array([r["qwk"] for r in log["folds"]])
    print(f"QWK validation 5 fold: {q.mean():.4f} ± {q.std():.4f}. Tiếp theo: python src/evaluate.py --infer {run}")


if __name__ == "__main__":
    main()
