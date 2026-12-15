"""
phase2_prep.py — prepare the Phase 2 dataset (general AI vs real images).

Expected source: the CIFAKE dataset (real CIFAR-10 photos vs Stable
Diffusion generations), laid out as:

    <source>/train/REAL/*.jpg   <source>/train/FAKE/*.jpg
    <source>/test/REAL/*.jpg    <source>/test/FAKE/*.jpg

The discovery below is deliberately layout-tolerant (case-insensitive,
one level of nesting allowed) because dataset mirrors differ. If the
source is instead a flat real/ + fake/ tree, a fixed-seed 70/15/15
split is made, exactly like Phase 1.

Output: data_phase2/{train,val,test}/{fake,real}/ + prep_log.json.
Validation is carved out of the train split (seed 42) so the provided
test split is touched exactly once, by phase2_evaluate.py.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

from phase2_common import IMG_EXTS

SEED = 42


def _imgs(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)


def _find_class_dir(parent: Path, name: str) -> Path | None:
    """Find a subfolder named `name` (case-insensitive), one level deep."""
    if not parent.is_dir():
        return None
    for child in parent.iterdir():
        if child.is_dir() and child.name.lower() == name.lower():
            return child
    for child in parent.iterdir():
        if child.is_dir():
            hit = _find_class_dir_shallow(child, name)
            if hit is not None:
                return hit
    return None


def _find_class_dir_shallow(parent: Path, name: str) -> Path | None:
    for child in parent.iterdir():
        if child.is_dir() and child.name.lower() == name.lower():
            return child
    return None


def discover(source: Path):
    """Return {'train': (real_dir, fake_dir), 'test': (real_dir, fake_dir)|None}
    or {'flat': (real_dir, fake_dir)}."""
    train_dir = _find_class_dir(source, "train")
    test_dir = _find_class_dir(source, "test")
    if train_dir is not None:
        real_t = _find_class_dir(train_dir, "REAL")
        fake_t = _find_class_dir(train_dir, "FAKE")
        if real_t and fake_t:
            out = {"train": (real_t, fake_t), "test": None}
            if test_dir is not None:
                real_s = _find_class_dir(test_dir, "REAL")
                fake_s = _find_class_dir(test_dir, "FAKE")
                if real_s and fake_s:
                    out["test"] = (real_s, fake_s)
            return out
    real = _find_class_dir(source, "real")
    fake = _find_class_dir(source, "fake")
    if real and fake:
        return {"flat": (real, fake)}
    raise SystemExit(
        f"Could not find REAL/FAKE folders under {source}. "
        "Expected CIFAKE layout (train/REAL, train/FAKE, test/REAL, test/FAKE) "
        "or a flat real/ + fake/ tree."
    )


def _copy(files: list[Path], dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(f, dest / f.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", required=True)
    ap.add_argument("--out", default="data_phase2")
    ap.add_argument("--max-train-per-class", type=int, default=20000)
    ap.add_argument("--max-test-per-class", type=int, default=5000)
    ap.add_argument("--val-frac", type=float, default=0.10)
    args = ap.parse_args()

    rng = random.Random(SEED)
    source, out = Path(args.source_dir), Path(args.out)
    layout = discover(source)
    log: dict = {"seed": SEED, "source": str(source), "splits": {}}

    if "flat" in layout:
        real_dir, fake_dir = layout["flat"]
        pools = {}
        for cls, d in (("real", real_dir), ("fake", fake_dir)):
            files = _imgs(d)
            rng.shuffle(files)
            n = len(files)
            n_test = int(n * 0.15)
            n_val = int(n * 0.15)
            pools[cls] = {
                "test": files[:n_test],
                "val": files[n_test : n_test + n_val],
                "train": files[n_test + n_val :],
            }
    else:
        real_t, fake_t = layout["train"]
        pools = {}
        for cls, d in (("real", real_t), ("fake", fake_t)):
            files = _imgs(d)
            rng.shuffle(files)
            files = files[: args.max_train_per_class]
            n_val = int(len(files) * args.val_frac)
            pools[cls] = {"train": files[n_val:], "val": files[:n_val], "test": []}
        if layout["test"] is not None:
            real_s, fake_s = layout["test"]
            for cls, d in (("real", real_s), ("fake", fake_s)):
                files = _imgs(d)
                rng.shuffle(files)
                pools[cls]["test"] = files[: args.max_test_per_class]

    for split in ("train", "val", "test"):
        for cls in ("fake", "real"):
            files = pools[cls][split]
            if files:
                _copy(files, out / split / cls)
            log["splits"].setdefault(split, {})[cls] = len(files)

    (out / "prep_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log["splits"], indent=2))
    print(f"Prepared dataset at {out}")


if __name__ == "__main__":
    main()
