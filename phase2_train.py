"""
phase2_train.py — train the Phase 2 linear probe on frozen CLIP embeddings.

Steps: embed the train/val splits once (cached as .npy next to the run),
fit a logistic-regression head on train embeddings, and report validation
metrics for BOTH the probe and the zero-shot baseline. Model selection is
trivial here (one head, one config) — the val split exists to verify the
probe beats zero-shot before the test split is touched.

Output: runs/phase2_clip/head.joblib + train_log.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from phase2_common import ClipEncoder, embed_paths, split_files, zero_shot_paths
from phase2_evaluate import compute_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_phase2")
    ap.add_argument("--out", default="runs/phase2_clip")
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    encoder = ClipEncoder()

    cache = {}
    for split in ("train", "val"):
        emb_path = out / f"emb_{split}.npy"
        paths, labels = split_files(args.data, split)
        if emb_path.exists():
            emb = np.load(emb_path)
            assert len(emb) == len(labels), f"stale cache for {split}; delete {emb_path}"
        else:
            print(f"Embedding {split}: {len(paths)} images…")
            emb = embed_paths(encoder, paths, batch_size=args.batch)
            np.save(emb_path, emb)
        cache[split] = (emb, labels)

    train_emb, train_labels = cache["train"]
    val_emb, val_labels = cache["val"]

    head = LogisticRegression(max_iter=1000, C=1.0)
    head.fit(train_emb, train_labels)
    joblib.dump(head, out / "head.joblib")

    val_probe_fake = 1.0 - head.predict_proba(val_emb)[:, 1]
    val_paths, _ = split_files(args.data, "val")
    val_zs_fake = zero_shot_paths(encoder, val_paths, batch_size=args.batch)

    log = {
        "train_n": int(len(train_labels)),
        "val_n": int(len(val_labels)),
        "val_linear_probe": compute_metrics(val_labels, val_probe_fake),
        "val_zero_shot": compute_metrics(val_labels, val_zs_fake),
    }
    (out / "train_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))
    print(f"Head saved to {out / 'head.joblib'}")


if __name__ == "__main__":
    main()
