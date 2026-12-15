# Deepfake Detector — Real vs Fake Face Classifier

A complete, ready-to-run training pipeline that fine-tunes a pretrained
**EfficientNet** to classify face images as **real** or **deepfake**,
with face-crop preprocessing, compression-robust augmentation, honest
evaluation (accuracy **and** ROC-AUC, confusion matrix, per-manipulation
breakdown where supported), Grad-CAM explainability, and a Gradio demo.

Built as a portfolio project for a BSc Cyber Security final-year student.
Developed on Windows 11 with an RTX 3050 6 GB (CUDA PyTorch 2.6), but
everything also runs on Linux and on CPU (slower).

---

## Approach

1. **Transfer learning, not training from scratch.** The EfficientNet
   backbone keeps its ImageNet weights; only a fresh 2-class head is
   random. The network already understands edges, textures and face
   structure before it sees its first deepfake.
2. **Faces, not full frames.** Detectors are trained and evaluated on
   cropped faces (MTCNN detection + 35% margin). Full-frame models learn
   background shortcuts; face crops force the model onto the pixels that
   actually carry forgery artefacts.
3. **Compression augmentation.** Training randomly re-encodes images as
   JPEG (quality 30–95). Social platforms recompress every upload, and
   the high-frequency artefacts naive detectors rely on are exactly what
   recompression destroys — a detector that only works on pristine
   generator output is useless in the wild.
4. **Model selection on validation AUC** with early stopping, and a
   held-out test set that is touched exactly once, by `evaluate.py`.
5. **Explainability built in.** Grad-CAM heatmaps show *where* the model
   looks. Healthy: eyes, mouth, blending boundaries. Suspicious:
   backgrounds and corners (the model is cheating).

## The honest limitation (read this before quoting any number)

Deepfake detectors are notorious for scoring 95%+ on their own dataset
and dropping sharply on **unseen generators**. Every number this
pipeline produces is *in-distribution* unless you deliberately run a
**cross-dataset evaluation**: train on dataset A, run `evaluate.py`
against dataset B, and report both results side by side. That second
number — not the first — is the one that means something, and reporting
both is what separates a serious project from a tutorial clone.

---

## Datasets

| Option | What it is | Access |
|---|---|---|
| **Default (no login)** | `pujanpaudel/deepfake_face_classification` on Hugging Face — 32,134 balanced face images (16,060 real / 16,060 fake) derived from DF40, covering 40 techniques: face-swap, reenactment, entire-face synthesis, face editing. CC BY-NC 4.0. | `python download_data.py` — plain HTTPS, no account, no Kaggle |
| Larger alternative | Kaggle **"140k Real and Fake Faces"** (70k real FFHQ + 70k StyleGAN fakes) | Needs a free Kaggle account; download + unzip manually, then use `--source-dir` |
| Research benchmark | FaceForensics++ (1,000 real videos + 4 manipulation methods) | Request form on the official site; frame extraction is on you |

Dataset page for the default source:
https://huggingface.co/datasets/pujanpaudel/deepfake_face_classification

`download_data.py --source-dir <folder>` accepts **any** folder laid out
as `real/` + `fake/` subfolders, so swapping datasets later is a
one-flag change — which is also exactly how you set up the cross-dataset
evaluation described above.

---

## Run order

### 0. Environment

```bash
git clone https://github.com/sagardahiya2945/deepfake-detector.git
cd deepfake-detector
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

For GPU training, install the CUDA build of torch first — see
https://pytorch.org/get-started/locally/.

### 1. Download data

```bash
python download_data.py                        # -> data_raw/real, data_raw/fake
# quick smoke run instead:
python download_data.py --max-per-class 3000
# or a local dataset (e.g. Kaggle 140k):
python download_data.py --source-dir /path/to/140k-real-and-fake-faces
```

### 2. Prepare (face-detect, crop, split 70/15/15)

```bash
python prep_data.py                            # B0: 224x224 crops -> data_prepared/
python prep_data.py --model b4                 # B4: 380x380 crops
```

Counts of saved / no-face / unreadable images land in
`data_prepared/prep_log.json`.

### 3. Train

```bash
python train.py --data data_prepared --model b0 --epochs 15 --out runs/b0_v1
python train.py --data data_prepared --model b4 --batch 8  --out runs/b4_v1
```

Defaults are sized for 6 GB VRAM with mixed precision: batch 32 (B0) /
8 (B4). Best checkpoint (by val AUC) → `runs/<name>/best.pt`;
per-epoch metrics → `training_log.csv`.

### 4. Evaluate (test split, once)

```bash
python evaluate.py --data data_prepared --ckpt runs/b0_v1/best.pt --out runs/b0_v1/eval
```

Writes `metrics.json` + `report.md` with accuracy, ROC-AUC, confusion
matrix and per-class precision/recall. If a test folder is laid out as
`test/fake/<manipulation>/…`, the report also breaks down the detection
rate per manipulation type.

### 5. Explain one image

```bash
python gradcam.py --ckpt runs/b0_v1/best.pt --image some_face.jpg --out overlay.png
```

### 6. Demo

```bash
python app.py --ckpt runs/b0_v1/best.pt        # http://127.0.0.1:7860
```

Upload a photo → face crop → REAL/FAKE verdict with confidence %,
class probabilities, and the Grad-CAM overlay.

### 7. Phase 2 — CLIP linear probe

Phase 2 freezes a CLIP ViT-B/32 image encoder and trains a small
logistic-regression head on its embeddings, benchmarked against the
zero-shot CLIP baseline.

```bash
python phase2_prep.py --source-dir /path/to/real-fake-dataset   # -> data_phase2/
python phase2_train.py --data data_phase2 --out runs/phase2_clip
python phase2_evaluate.py --data data_phase2 --head runs/phase2_clip/head.joblib --out results
python app2.py --head runs/phase2_clip/head.joblib              # demo on http://127.0.0.1:7861
```

---

## How results should be reported

- Always report **accuracy and ROC-AUC together** — accuracy alone hides
  threshold and balance effects.
- Include the **confusion matrix** and per-class recall: in this domain
  "fake recall" (how many fakes slip through as real) is usually the
  number that matters.
- State the dataset, the split seed (42), the model variant, and the
  number of images actually used (from `prep_log.json`, after no-face
  skips — not the raw download count).
- If you evaluate on a second dataset, label the first result
  *in-distribution* and the second *cross-dataset*, and lead with the
  cross-dataset number.
- Show 2–3 Grad-CAM overlays in the write-up, including at least one
  failure case, and say what the model was looking at.

## Project structure

```
deepfake-detector/
├── README.md
├── requirements.txt
├── detector_common.py        # shared: model builder, checkpoint IO, FaceCropper
├── download_data.py          # HF download (no login) or local real/fake folder
├── prep_data.py              # face crop + fixed-seed 70/15/15 splits
├── train.py                  # EfficientNet fine-tune (AMP, early stop on val AUC)
├── evaluate.py               # accuracy / AUC / confusion matrix / report.md
├── gradcam.py                # Grad-CAM overlay for a single image
├── app.py                    # Gradio demo (verdict + confidence + Grad-CAM)
├── deepfake_detector_v1.ipynb      # Kaggle notebook: Phase 1 training run
├── phase2_common.py          # Phase 2 shared: CLIP embeddings, labels, metrics
├── phase2_prep.py            # Phase 2 dataset prep
├── phase2_train.py           # Phase 2 linear-probe head training
├── phase2_evaluate.py        # Phase 2 evaluation vs zero-shot baseline
├── app2.py                   # Phase 2 Gradio demo (port 7861)
├── deepfake_detector_phase2.ipynb  # Kaggle notebook: Phase 2 run
├── results/                  # held-out test metrics + reports
└── tests/                    # Phase 2 pure-logic test suite
```

## Notes & caveats

- Class convention everywhere: **fake = 0, real = 1** (alphabetical,
  matching `ImageFolder`); AUC treats *fake* as the positive class.
- If `facenet-pytorch` is missing, face detection falls back to OpenCV's
  Haar cascade automatically — expect more no-face skips on profile or
  occluded faces.
- The default HF dataset is CC BY-NC 4.0 (research/education use).
- This is a research/portfolio model, **not** forensic evidence about
  any real image or person.
