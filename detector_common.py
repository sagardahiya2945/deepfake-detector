"""
detector_common.py — shared building blocks for the deepfake detector.

Everything more than one script needs lives here so train.py, evaluate.py,
gradcam.py and app.py can never drift apart:

  * the class convention (0 = fake, 1 = real)
  * input sizes per EfficientNet variant
  * build_model()   — pretrained EfficientNet with a fresh 2-class head
  * load_checkpoint() — rebuild a trained model from a checkpoint file
  * FaceCropper     — MTCNN face detection with an OpenCV Haar fallback

Class convention: torchvision's ImageFolder assigns class indices
alphabetically, so a folder layout of fake/ + real/ gives fake=0, real=1.
We hard-code that order here and train.py asserts the dataset agrees.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torchvision import models, transforms

CLASSES = ["fake", "real"]
FAKE_IDX, REAL_IDX = 0, 1

# EfficientNet input resolutions (the sizes the pretrained weights expect).
IMG_SIZES = {"b0": 224, "b4": 380}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_model(arch: str = "b0", pretrained: bool = True, num_classes: int = 2) -> nn.Module:
    """Pretrained EfficientNet (torchvision) with the classifier head
    replaced by a fresh Linear layer for `num_classes` outputs.

    Only the head is randomly initialised; the backbone keeps its ImageNet
    weights, which is the whole point of transfer learning — the network
    already knows edges, textures and face structure before it sees a
    single deepfake.
    """
    arch = arch.lower()
    if arch == "b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
    elif arch == "b4":
        weights = models.EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b4(weights=weights)
    else:
        raise ValueError(f"Unknown arch {arch!r}; use 'b0' or 'b4'.")

    # torchvision EfficientNet classifier is Sequential(Dropout, Linear).
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def load_checkpoint(path, device: str | None = None):
    """Rebuild a model from a checkpoint saved by train.py.

    Returns (model, checkpoint_dict). The checkpoint stores the arch,
    input size and class order alongside the weights, so evaluation and
    the demo always preprocess exactly the way training did.
    """
    device = device or default_device()
    ckpt = torch.load(path, map_location=device, weights_only=False)
    arch = ckpt.get("arch", "b0")
    classes = ckpt.get("classes", CLASSES)
    model = build_model(arch, pretrained=False, num_classes=len(classes))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, ckpt


def inference_transform(img_size: int) -> transforms.Compose:
    """The exact preprocessing used at evaluation / demo time."""
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class FaceCropper:
    """Detect the largest face in an image and crop it with a margin.

    Primary detector: facenet-pytorch's MTCNN (accurate, can run on GPU).
    Fallback: OpenCV's Haar cascade — always available once opencv-python
    is installed, but weaker (misses profile / occluded faces more often).
    The fallback exists so the pipeline still runs end-to-end on a machine
    where facenet-pytorch failed to install.
    """

    def __init__(self, device: str | None = None, margin: float = 0.35, min_face_size: int = 20):
        self.margin = margin
        self.device = device or default_device()
        self._mtcnn = None
        self._haar = None
        self.detector_name = None
        try:
            from facenet_pytorch import MTCNN

            self._mtcnn = MTCNN(keep_all=False, min_face_size=min_face_size, device=self.device)
            self.detector_name = "mtcnn"
        except Exception as exc:  # ImportError or a runtime failure -> fall back
            print(f"[FaceCropper] MTCNN unavailable ({exc}); using OpenCV Haar cascade instead.")
            import cv2

            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self._haar = cv2.CascadeClassifier(cascade_path)
            if self._haar.empty():
                raise RuntimeError(f"Haar cascade failed to load from {cascade_path}")
            self.detector_name = "haar"

    def _detect_box(self, image: Image.Image):
        """Return (x1, y1, x2, y2) of the largest face, or None."""
        if self._mtcnn is not None:
            boxes, _probs = self._mtcnn.detect(image)
            if boxes is None:
                return None
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            return boxes[int(np.argmax(areas))]

        import cv2

        gray = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
        faces = self._haar.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        return np.array([x, y, x + w, y + h], dtype=float)

    def crop(self, image: Image.Image):
        """Return (cropped_image, box) or (None, None) when no face is found.

        The box is expanded by `margin` on every side (deepfake artefacts
        often live at the blending boundary, just outside the tight face
        box) and clamped to the image bounds.
        """
        image = image.convert("RGB")
        box = self._detect_box(image)
        if box is None:
            return None, None
        x1, y1, x2, y2 = (float(v) for v in box)
        w, h = x2 - x1, y2 - y1
        mx, my = w * self.margin, h * self.margin
        x1 = max(0, int(x1 - mx))
        y1 = max(0, int(y1 - my))
        x2 = min(image.width, int(x2 + mx))
        y2 = min(image.height, int(y2 + my))
        if x2 <= x1 or y2 <= y1:
            return None, None
        return image.crop((x1, y1, x2, y2)), (x1, y1, x2, y2)
