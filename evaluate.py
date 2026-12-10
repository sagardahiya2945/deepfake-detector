"""
evaluate.py — honest test-set evaluation of a trained checkpoint.

Reports, on the held-out test split (never seen in training or in
early-stopping decisions):
  * accuracy at the default 0.5 threshold
  * ROC-AUC (threshold-free ranking quality)
  * confusion matrix
  * per-class precision / recall / F1

…and writes metrics.json + report.md into the output folder.

Per-manipulation breakdown: if the test split's fake/ folder is itself
organised into subfolders by manipulation type (e.g. test/fake/deepfakes/,
test/fake/faceswap/), the report also gives the detection rate (recall)
for each manipulation separately — the number that actually shows WHERE
a detector is weak. With the flat layout prep_data.py produces, that
section is skipped and the report says why.

A note that belongs in every deepfake project: these numbers are
IN-DISTRIBUTION. A detector that scores 97% here can drop sharply on a
generator it never trained on. Quote cross-dataset results (train on
one dataset, test on another) before claiming anything about "real
world" performance.

Usage:
    python evaluate.py --data data_prepared --ckpt runs/b0_v1/best.pt --out runs/b0_v1/eval
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from detector_common import CLASSES, FAKE_IDX, IMG_EXTS, default_device, inference_transform, load_checkpoint


class FileListDataset(Dataset):
    """(path, label, subgroup) items — subgroup enables per-manipulation stats."""

    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label, _subgroup = self.items[i]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


def collect_items(split_dir: Path):
    items = []
    for cls in CLASSES:
        cdir = split_dir / cls
        if not cdir.is_dir():
            raise SystemExit(f"Missing {cdir}")
        for p in sorted(cdir.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                rel = p.relative_to(cdir)
                subgroup = rel.parts[0] if len(rel.parts) > 1 else "all"
                items.append((p, CLASSES.index(cls), subgroup))
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data_prepared", help="prepared dataset root")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--ckpt", required=True, help="checkpoint written by train.py")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default=None, help="output folder (default: alongside the checkpoint)")
    args = ap.parse_args()

    device = torch.device(default_device())
    model, ckpt = load_checkpoint(args.ckpt, device.type)
    img_size = ckpt.get("img_size", 224)

    items = collect_items(Path(args.data) / args.split)
    ds = FileListDataset(items, inference_transform(img_size))
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=2)
    print(f"Evaluating {len(items)} images from split '{args.split}' on {device} …")

    # All metrics are computed in binary form where 1 = FAKE (the positive
    # class) and 0 = real. y holds class indices (fake=0, real=1), so the
    # conversion is: binary = 1 where the class index is FAKE_IDX.
    y_true_bin, y_pred_bin, prob_fake = [], [], []
    with torch.no_grad():
        for x, y in loader:
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x.to(device))
            probs = torch.softmax(logits.float(), dim=1)[:, FAKE_IDX].cpu()
            prob_fake.extend(probs.tolist())
            y_pred_bin.extend((probs >= 0.5).long().tolist())  # 1 = predicted fake
            y_true_bin.extend((y == FAKE_IDX).long().tolist())  # 1 = actually fake

    acc = accuracy_score(y_true_bin, y_pred_bin)
    auc = roc_auc_score(y_true_bin, prob_fake)
    # Rows = truth, columns = prediction, label order [real(0), fake(1)]:
    #   cm = [[real->real, real->fake], [fake->real, fake->fake]]
    cm = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1])
    report = classification_report(
        y_true_bin, y_pred_bin, target_names=["real", "fake"], output_dict=True, zero_division=0
    )

    # Per-manipulation detection rate (only when fake/ has subfolders).
    per_manip: dict[str, dict] = {}
    subgroups = defaultdict(lambda: [0, 0])  # name -> [detected_as_fake, total]
    for (_p, label, subgroup), pred_bin in zip(items, y_pred_bin):
        if label == FAKE_IDX and subgroup != "all":
            subgroups[subgroup][1] += 1
            subgroups[subgroup][0] += int(pred_bin == 1)
    for name, (det, tot) in sorted(subgroups.items()):
        per_manip[name] = {"n": tot, "detection_rate": round(det / tot, 4) if tot else None}

    metrics = {
        "checkpoint": str(args.ckpt),
        "split": args.split,
        "n_images": len(items),
        "accuracy": round(acc, 4),
        "roc_auc": round(auc, 4),
        "confusion_matrix_fake_positive_form": {
            "real_as_real": int(cm[0][0]),
            "real_as_fake": int(cm[0][1]),
            "fake_as_real": int(cm[1][0]),
            "fake_as_fake": int(cm[1][1]),
        },
        "per_class": {
            name: {
                "precision": round(report[name]["precision"], 4),
                "recall": round(report[name]["recall"], 4),
                "f1": round(report[name]["f1-score"], 4),
                "support": int(report[name]["support"]),
            }
            for name in ("real", "fake")
        },
        "per_manipulation": per_manip,
    }

    out_dir = Path(args.out) if args.out else Path(args.ckpt).parent / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    lines = [
        "# Evaluation report",
        "",
        f"- Checkpoint: `{args.ckpt}`",
        f"- Split: **{args.split}** ({len(items)} images)",
        f"- **Accuracy: {acc:.4f}**",
        f"- **ROC-AUC: {auc:.4f}**",
        "",
        "## Confusion matrix (rows = truth, columns = prediction)",
        "",
        "| | predicted real | predicted fake |",
        "|---|---|---|",
        f"| actually real | {cm[0][0]} | {cm[0][1]} |",
        f"| actually fake | {cm[1][0]} | {cm[1][1]} |",
        "",
        "## Per-class metrics",
        "",
        "| class | precision | recall | F1 | support |",
        "|---|---|---|---|---|",
    ]
    for name in ("real", "fake"):
        m = metrics["per_class"][name]
        lines.append(f"| {name} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['support']} |")
    lines += ["", "## Per-manipulation detection rate", ""]
    if per_manip:
        lines += ["| manipulation | images | detected as fake |", "|---|---|---|"]
        for name, m in per_manip.items():
            lines.append(f"| {name} | {m['n']} | {m['detection_rate']:.4f} |")
    else:
        lines.append(
            "Not available: the test split's `fake/` folder is flat (no per-manipulation "
            "subfolders). To get this breakdown, evaluate against a dataset laid out as "
            "`test/fake/<manipulation>/…` + `test/real/…`."
        )
    lines += [
        "",
        "## How to read these numbers",
        "",
        "Accuracy and AUC here are **in-distribution**: the test images come from the same "
        "sources as the training data. Deepfake detectors routinely lose a large margin on "
        "unseen generators, so treat these as an upper bound. For an honest generalisation "
        "claim, run this same script against a DIFFERENT dataset (cross-dataset evaluation) "
        "and report both numbers side by side.",
        "",
    ]
    (out_dir / "report.md").write_text("\n".join(lines))

    print(f"accuracy={acc:.4f}  auc={auc:.4f}")
    print(f"metrics -> {out_dir / 'metrics.json'}")
    print(f"report  -> {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
