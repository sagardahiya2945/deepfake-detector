"""
train.py — fine-tune a pretrained EfficientNet as a real/fake face classifier.

Design choices (and why):

  * Transfer learning: ImageNet-pretrained backbone, fresh 2-class head.
    Training a CNN from scratch on ~30k faces would be slower AND worse.
  * Augmentation is the robustness story, not a garnish:
      - random JPEG recompression — social platforms recompress every
        upload, and the high-frequency artefacts a naive detector leans
        on are exactly what recompression destroys;
      - horizontal flip, small rotation, mild colour jitter.
  * Mixed precision (AMP) so EfficientNet fits comfortably in the Dell's
    6 GB of VRAM; the batch auto-defaults smaller for B4's 380px inputs.
  * Early stopping + best-checkpoint selection on VALIDATION AUC, not
    accuracy: AUC is threshold-free, so it measures ranking quality even
    if the best decision threshold isn't 0.5.
  * Every epoch is appended to training_log.csv in the output folder —
    the learning curve belongs in the project report.

Usage:
    python train.py --data data_prepared --model b0 --epochs 15 --out runs/b0_v1
    python train.py --data data_prepared --model b4 --batch 8 --out runs/b4_v1
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from detector_common import (
    CLASSES,
    FAKE_IDX,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZES,
    build_model,
    default_device,
)


class RandomJPEGCompression:
    """Re-encode the image as JPEG at a random quality, with probability p."""

    def __init__(self, p: float = 0.5, quality: tuple[int, int] = (30, 95)):
        self.p = p
        self.quality = quality

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        q = random.randint(*self.quality)
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


def train_transform(img_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02),
            RandomJPEGCompression(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def eval_transform(img_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def run_epoch(model, loader, criterion, device, use_amp, optimizer=None):
    """One pass over `loader`. Trains when optimizer is given, else evaluates.

    Returns (mean_loss, accuracy, auc) where AUC treats FAKE as the
    positive class and uses the model's P(fake).
    """
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    all_labels_fake, all_prob_fake = [], []

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                # GradScaler is created once in main and stashed on the model
                # wrapper attribute to keep this helper's signature simple.
                scaler = run_epoch.scaler
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            probs = torch.softmax(logits.float(), dim=1)
            all_prob_fake.extend(probs[:, FAKE_IDX].detach().cpu().tolist())
            all_labels_fake.extend((y == FAKE_IDX).cpu().tolist())
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)

    auc = roc_auc_score(all_labels_fake, all_prob_fake) if len(set(all_labels_fake)) == 2 else float("nan")
    return total_loss / n, correct / n, auc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data_prepared", help="prepared dataset root (train/val/test)")
    ap.add_argument("--model", choices=["b0", "b4"], default="b0")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=None, help="default: 32 for b0, 8 for b4")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=4, help="early stop after N epochs without val-AUC gain")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="runs/exp1")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(default_device())
    batch = args.batch or (32 if args.model == "b0" else 8)
    img_size = IMG_SIZES[args.model]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data = Path(args.data)
    train_ds = datasets.ImageFolder(data / "train", transform=train_transform(img_size))
    val_ds = datasets.ImageFolder(data / "val", transform=eval_transform(img_size))
    assert train_ds.classes == CLASSES, (
        f"Expected class folders {CLASSES}, found {train_ds.classes}. "
        "The data root must contain train/{fake,real}."
    )
    print(f"train={len(train_ds)}  val={len(val_ds)}  classes={train_ds.classes}")
    print(f"device={device}  model=EfficientNet-{args.model.upper()}  input={img_size}px  batch={batch}")

    # num_workers=2 is safe on Windows (with the __main__ guard below) and Linux.
    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=2, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))

    model = build_model(args.model, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    use_amp = device.type == "cuda"
    run_epoch.scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    (out / "config.json").write_text(json.dumps(vars(args) | {"img_size": img_size, "device": str(device)}, indent=2))
    log_path = out / "training_log.csv"
    log_file = open(log_path, "w", newline="")
    log_writer = csv.writer(log_file)
    log_writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_auc", "lr", "seconds"])

    best_auc, epochs_without_gain = -1.0, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc, _ = run_epoch(model, train_loader, criterion, device, use_amp, optimizer)
        va_loss, va_acc, va_auc = run_epoch(model, val_loader, criterion, device, use_amp)
        scheduler.step()
        secs = time.time() - t0
        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"epoch {epoch:2d}/{args.epochs}  train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
            f"val loss {va_loss:.4f} acc {va_acc:.4f} auc {va_auc:.4f} | {secs:.0f}s"
        )
        log_writer.writerow([epoch, f"{tr_loss:.5f}", f"{tr_acc:.5f}", f"{va_loss:.5f}", f"{va_acc:.5f}", f"{va_auc:.5f}", f"{lr_now:.2e}", f"{secs:.1f}"])
        log_file.flush()

        if va_auc > best_auc + 1e-4:
            best_auc = va_auc
            epochs_without_gain = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "arch": args.model,
                    "img_size": img_size,
                    "classes": train_ds.classes,
                    "val_auc": best_auc,
                    "epoch": epoch,
                },
                out / "best.pt",
            )
            print(f"           -> new best val AUC {best_auc:.4f}, checkpoint saved")
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= args.patience:
                print(f"Early stopping: no val-AUC improvement for {args.patience} epochs.")
                break

    log_file.close()
    print(f"\nBest val AUC: {best_auc:.4f}  |  checkpoint: {out / 'best.pt'}  |  log: {log_path}")
    print("Next step: python evaluate.py --data", args.data, "--ckpt", out / "best.pt")


if __name__ == "__main__":
    main()
