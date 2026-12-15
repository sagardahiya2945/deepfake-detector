"""Tests for Phase 2 pure logic (no CLIP weights needed).

Covers: dataset discovery/splitting determinism, the label convention,
and the metrics math on synthetic scores. The CLIP-dependent paths are
exercised end-to-end by the Kaggle run, not here.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from phase2_common import FAKE_IDX, REAL_IDX, split_files  # noqa: E402
from phase2_evaluate import compute_metrics  # noqa: E402
import phase2_prep  # noqa: E402


def _mk_img(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color=(128, 64, 32)).save(path)


def _cifake_tree(root: Path, n_train=20, n_test=10):
    for split, n in (("train", n_train), ("test", n_test)):
        for cls in ("REAL", "FAKE"):
            for i in range(n):
                _mk_img(root / split / cls / f"{cls.lower()}_{i}.jpg")


def test_discover_cifake_layout(tmp_path):
    _cifake_tree(tmp_path)
    layout = phase2_prep.discover(tmp_path)
    assert "train" in layout and layout["test"] is not None


def test_prep_is_deterministic_and_balanced(tmp_path):
    src = tmp_path / "src"
    _cifake_tree(src, n_train=40, n_test=16)
    out1, out2 = tmp_path / "o1", tmp_path / "o2"
    for out in (out1, out2):
        import subprocess

        subprocess.run(
            [sys.executable, "phase2_prep.py", "--source-dir", str(src), "--out", str(out)],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
            capture_output=True,
        )
    log1 = json.loads((out1 / "prep_log.json").read_text())
    assert log1["splits"]["train"]["fake"] == log1["splits"]["train"]["real"]
    assert log1["splits"]["test"]["fake"] == 16
    names1 = sorted(p.name for p in (out1 / "train" / "fake").iterdir())
    names2 = sorted(p.name for p in (out2 / "train" / "fake").iterdir())
    assert names1 == names2  # same seed -> same split


def test_split_files_label_convention(tmp_path):
    for cls in ("fake", "real"):
        for i in range(3):
            _mk_img(tmp_path / "test" / cls / f"{cls}{i}.jpg")
    paths, labels = split_files(tmp_path, "test")
    assert len(paths) == 6
    assert set(labels.tolist()) == {FAKE_IDX, REAL_IDX}
    # fake files come first (sorted per class, fake block then real block)
    assert labels[:3].tolist() == [FAKE_IDX] * 3


def test_metrics_perfect_and_random():
    labels = np.array([0, 0, 1, 1])  # fake, fake, real, real
    perfect = compute_metrics(labels, np.array([0.9, 0.8, 0.1, 0.2]))
    assert perfect["accuracy"] == 1.0
    assert perfect["roc_auc_fake_positive"] == 1.0
    cm = perfect["confusion_matrix_rows_truth_real_fake"]
    assert cm == {"real_as_real": 2, "real_as_fake": 0, "fake_as_real": 0, "fake_as_fake": 2}
    coin = compute_metrics(labels, np.array([0.5, 0.5, 0.5, 0.5]))
    assert coin["accuracy"] == pytest.approx(0.5)
