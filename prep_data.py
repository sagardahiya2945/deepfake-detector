"""
prep_data.py — turn a raw real/fake pool into clean, model-ready splits.

For every image in <src>/real and <src>/fake:
  1. detect the largest face (MTCNN, OpenCV Haar fallback),
  2. crop it with a margin (artefacts often sit at the blend boundary),
  3. resize to the model's input size (224 for EfficientNet-B0,
     380 for B4),
  4. save it into train/val/test according to a fixed-seed, stratified
     70/15/15 split — the split is decided per class BEFORE processing,
     so every run with the same seed produces identical splits.

Images with no detectable face are skipped and counted — feeding the
model faceless images would teach it background shortcuts instead of
forgery artefacts. A prep_log.json with all counts lands in the output
folder so the numbers can be quoted in the project report.

Usage:
    python prep_data.py                                  # data_raw -> data_prepared (B0 size)
    python prep_data.py --model b4                       # 380x380 crops for EfficientNet-B4
    python prep_data.py --src data_raw --out data_prepared --limit 2000   # quick subset
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageFile

from detector_common import CLASSES, IMG_EXTS, IMG_SIZES, FaceCropper

# Tolerate slightly truncated JPEGs instead of crashing a 30k-image run.
ImageFile.LOAD_TRUNCATED_IMAGES = True

SPLITS = ("train", "val", "test")
RATIOS = (0.70, 0.15, 0.15)  # train / val / test


def split_assignment(n: int, seed: int) -> list[str]:
    """A shuffled list of split names, exactly RATIOS-proportioned."""
    n_train = int(n * RATIOS[0])
    n_val = int(n * RATIOS[1])
    names = ["train"] * n_train + ["val"] * n_val + ["test"] * (n - n_train - n_val)
    random.Random(seed).shuffle(names)
    return names


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="data_raw", help="folder with real/ and fake/ subfolders")
    ap.add_argument("--out", default="data_prepared", help="output folder for the splits")
    ap.add_argument("--model", choices=["b0", "b4"], default="b0", help="sets crop size (b0=224, b4=380)")
    ap.add_argument("--size", type=int, default=None, help="override crop size in px")
    ap.add_argument("--margin", type=float, default=0.35, help="face-box margin fraction (default 0.35)")
    ap.add_argument("--seed", type=int, default=42, help="split shuffle seed (default 42)")
    ap.add_argument("--limit", type=int, default=None, help="max images per class (quick runs)")
    args = ap.parse_args()

    size = args.size or IMG_SIZES[args.model]
    src, out = Path(args.src), Path(args.out)
    for split in SPLITS:
        for cls in CLASSES:
            (out / split / cls).mkdir(parents=True, exist_ok=True)

    cropper = FaceCropper(margin=args.margin)
    print(f"Face detector: {cropper.detector_name} | crop size: {size}x{size} | seed: {args.seed}")

    log: dict = {"detector": cropper.detector_name, "size": size, "seed": args.seed, "classes": {}}

    for cls in CLASSES:
        cls_dir = src / cls
        if not cls_dir.is_dir():
            raise SystemExit(f"Missing {cls_dir} — run download_data.py first.")
        files = sorted(p for p in cls_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
        if args.limit is not None:
            files = files[: args.limit]
        assignment = split_assignment(len(files), args.seed + CLASSES.index(cls))

        stats = {s: {"saved": 0, "no_face": 0, "unreadable": 0} for s in SPLITS}
        for i, (path, split) in enumerate(zip(files, assignment), 1):
            try:
                img = Image.open(path)
                img.load()
            except Exception:
                stats[split]["unreadable"] += 1
                continue
            face, _box = cropper.crop(img)
            if face is None:
                stats[split]["no_face"] += 1
                continue
            face = face.resize((size, size), Image.BILINEAR)
            face.save(out / split / cls / f"{cls}_{i:06d}.jpg", quality=92)
            stats[split]["saved"] += 1
            if i % 500 == 0:
                print(f"  {cls}: {i}/{len(files)} processed")

        log["classes"][cls] = {"total": len(files), "splits": stats}
        saved = sum(s["saved"] for s in stats.values())
        noface = sum(s["no_face"] for s in stats.values())
        unread = sum(s["unreadable"] for s in stats.values())
        print(f"{cls}: {len(files)} in -> {saved} crops saved, {noface} skipped (no face), {unread} unreadable")

    (out / "prep_log.json").write_text(json.dumps(log, indent=2))
    print(f"\nDone -> {out}/  (counts in prep_log.json)")
    print("Next step: python train.py --data", args.out)


if __name__ == "__main__":
    main()
