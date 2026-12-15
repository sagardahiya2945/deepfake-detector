"""
phase2_evaluate.py — metrics for Phase 2, shared by training and the
final test evaluation.

Convention (same as Phase 1): labels are fake=0 / real=1, scores are
P(fake), and ROC-AUC treats *fake* (AI-generated) as the positive class.
The confusion matrix is reported in Phase 1's layout — rows = truth,
columns = prediction, ordered [real, fake] — so Phase 1 and Phase 2
reports read identically.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from phase2_common import FAKE_IDX, REAL_IDX


def compute_metrics(labels: np.ndarray, fake_prob: np.ndarray) -> dict:
    labels = np.asarray(labels)
    fake_prob = np.asarray(fake_prob, dtype=float)
    pred_fake = fake_prob >= 0.5
    pred = np.where(pred_fake, FAKE_IDX, REAL_IDX)

    # AUC with fake as the positive class.
    y_pos = (labels == FAKE_IDX).astype(int)
    auc = float(roc_auc_score(y_pos, fake_prob)) if len(set(y_pos)) == 2 else None

    # Confusion in [real, fake] order: rows truth, cols prediction.
    cm = confusion_matrix(labels, pred, labels=[REAL_IDX, FAKE_IDX])
    report = classification_report(
        labels, pred, target_names=["fake", "real"], output_dict=True, zero_division=0
    )
    return {
        "n": int(len(labels)),
        "accuracy": float(accuracy_score(labels, pred)),
        "roc_auc_fake_positive": auc,
        "confusion_matrix_rows_truth_real_fake": {
            "real_as_real": int(cm[0, 0]),
            "real_as_fake": int(cm[0, 1]),
            "fake_as_real": int(cm[1, 0]),
            "fake_as_fake": int(cm[1, 1]),
        },
        "per_class": {
            cls: {
                "precision": float(report[cls]["precision"]),
                "recall": float(report[cls]["recall"]),
                "f1": float(report[cls]["f1-score"]),
                "support": int(report[cls]["support"]),
            }
            for cls in ("fake", "real")
        },
    }


def metrics_markdown(title: str, m: dict) -> str:
    cm = m["confusion_matrix_rows_truth_real_fake"]
    auc = m["roc_auc_fake_positive"]
    return "\n".join(
        [
            f"### {title}",
            f"- n = {m['n']}",
            f"- Accuracy: **{m['accuracy']:.4f}**",
            f"- ROC-AUC (fake as positive): **{auc:.4f}**" if auc is not None else "- ROC-AUC: n/a",
            f"- Confusion (rows = truth): real→real {cm['real_as_real']}, "
            f"real→fake {cm['real_as_fake']}, fake→real {cm['fake_as_real']}, "
            f"fake→fake {cm['fake_as_fake']}",
            f"- Fake: P {m['per_class']['fake']['precision']:.3f} / "
            f"R {m['per_class']['fake']['recall']:.3f} / F1 {m['per_class']['fake']['f1']:.3f}",
            f"- Real: P {m['per_class']['real']['precision']:.3f} / "
            f"R {m['per_class']['real']['recall']:.3f} / F1 {m['per_class']['real']['f1']:.3f}",
            "",
        ]
    )


if __name__ == "__main__":
    # Final test evaluation — run once, on the held-out test split.
    import argparse
    import json
    from pathlib import Path

    import joblib

    from phase2_common import ClipEncoder, embed_paths, split_files, zero_shot_paths

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_phase2")
    ap.add_argument("--head", default="runs/phase2_clip/head.joblib")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    paths, labels = split_files(args.data, "test")
    print(f"Test split: {len(paths)} images")
    encoder = ClipEncoder()
    emb = embed_paths(encoder, paths)
    head = joblib.load(args.head)
    probe_fake_prob = 1.0 - head.predict_proba(emb)[:, 1]
    zs_fake_prob = zero_shot_paths(encoder, paths)

    results = {
        "dataset": "CIFAKE test split (Stable Diffusion vs CIFAR-10 real)",
        "label_scope": "in-distribution",
        "linear_probe": compute_metrics(labels, probe_fake_prob),
        "zero_shot": compute_metrics(labels, zs_fake_prob),
    }
    (out / "phase2-test-metrics.json").write_text(json.dumps(results, indent=2))
    md = "\n".join(
        [
            "# Phase 2 (CLIP general AI-image detector) — test evaluation",
            "",
            "Dataset: CIFAKE held-out test split — real CIFAR-10 photos vs",
            "Stable Diffusion generations. These numbers are **in-distribution**:",
            "the same generator family appears in train and test. Performance on",
            "unseen generators (Midjourney, DALL·E, Flow/Veo stills) will be lower",
            "and is the number that matters in the wild — see the README.",
            "",
            metrics_markdown("Linear probe on frozen CLIP embeddings", results["linear_probe"]),
            metrics_markdown("Zero-shot CLIP (prompt pair, no training)", results["zero_shot"]),
        ]
    )
    (out / "phase2-test-report.md").write_text(md)
    print(md)
