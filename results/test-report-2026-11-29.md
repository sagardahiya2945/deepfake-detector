# Evaluation report

- Checkpoint: `/kaggle/input/notebooks/sagardahiya2945/deepfake-detector-v1/runs/b0_v1/best.pt`
- Split: **test** (5829 images)
- **Accuracy: 0.9921**
- **ROC-AUC: 0.9995**

## Confusion matrix (rows = truth, columns = prediction)

| | predicted real | predicted fake |
|---|---|---|
| actually real | 2816 | 29 |
| actually fake | 17 | 2967 |

## Per-class metrics

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| real | 0.9940 | 0.9898 | 0.9919 | 2845 |
| fake | 0.9903 | 0.9943 | 0.9923 | 2984 |

## Per-manipulation detection rate

Not available: the test split's `fake/` folder is flat (no per-manipulation subfolders). To get this breakdown, evaluate against a dataset laid out as `test/fake/<manipulation>/…` + `test/real/…`.

## How to read these numbers

Accuracy and AUC here are **in-distribution**: the test images come from the same sources as the training data. Deepfake detectors routinely lose a large margin on unseen generators, so treat these as an upper bound. For an honest generalisation claim, run this same script against a DIFFERENT dataset (cross-dataset evaluation) and report both numbers side by side.
