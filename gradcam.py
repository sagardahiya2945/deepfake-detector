"""
gradcam.py — Grad-CAM heatmaps: WHERE is the model looking?

Grad-CAM takes the gradients of the target class score with respect to
the last convolutional feature maps, averages them into per-channel
weights, and produces a heatmap of the regions that pushed the decision.
For a deepfake detector this is the difference between a black-box demo
and an explainable one: a healthy model lights up on eyes, mouth, teeth
and blending boundaries — a cheating one lights up on backgrounds and
image corners (a red flag worth more than a point of accuracy).

Works on a single image from the CLI, and exposes gradcam_overlay() so
app.py can reuse exactly the same code.

Usage:
    python gradcam.py --ckpt runs/b0_v1/best.pt --image some_face.jpg --out overlay.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from detector_common import (
    CLASSES,
    FaceCropper,
    default_device,
    inference_transform,
    load_checkpoint,
)


def gradcam_overlay(model, pil_image: Image.Image, img_size: int, device: str, target_idx: int | None = None):
    """Return (overlay_image, predicted_idx, probs) for one (already
    face-cropped) image. If target_idx is None, explains the predicted class.
    """
    x = inference_transform(img_size)(pil_image).unsqueeze(0).to(device)

    captured = {}

    def fwd_hook(_module, _inp, out):
        captured["activations"] = out
        out.retain_grad()  # non-leaf tensor: keep its gradient for later

    # EfficientNet's features[-1] is the final MBConv block — the last
    # spatial feature map before global pooling, which is what Grad-CAM needs.
    handle = model.features[-1].register_forward_hook(fwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1)[0]
            pred = int(torch.argmax(probs).item())
            target = pred if target_idx is None else target_idx
            logits[0, target].backward()
    finally:
        handle.remove()

    activations = captured["activations"]  # (1, C, H, W)
    grads = activations.grad  # (1, C, H, W)
    weights = grads.mean(dim=(2, 3), keepdim=True)  # global-average-pool the gradients
    cam = torch.relu((weights * activations).sum(dim=1))[0].detach().cpu().numpy()
    cam -= cam.min()
    if cam.max() > 0:
        cam /= cam.max()

    base = np.array(pil_image.convert("RGB").resize((img_size, img_size)))
    heat = cv2.applyColorMap(np.uint8(255 * cv2.resize(cam, (img_size, img_size))), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    overlay = np.clip(0.55 * base + 0.45 * heat, 0, 255).astype(np.uint8)
    return Image.fromarray(overlay), pred, probs.detach().cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="checkpoint written by train.py")
    ap.add_argument("--image", required=True, help="image to explain (a face is cropped first)")
    ap.add_argument("--out", default="gradcam_overlay.png")
    ap.add_argument("--target", choices=CLASSES, default=None, help="explain this class instead of the prediction")
    args = ap.parse_args()

    device = default_device()
    model, ckpt = load_checkpoint(args.ckpt, device)
    img_size = ckpt.get("img_size", 224)
    classes = ckpt.get("classes", CLASSES)

    img = Image.open(args.image).convert("RGB")
    cropper = FaceCropper()
    face, _box = cropper.crop(img)
    if face is None:
        print("No face detected — running Grad-CAM on the whole image instead.")
        face = img

    target_idx = classes.index(args.target) if args.target else None
    overlay, pred, probs = gradcam_overlay(model, face, img_size, device, target_idx)
    overlay.save(args.out)
    verdict = classes[pred]
    print(f"Prediction: {verdict.upper()}  (P(fake)={probs[CLASSES.index('fake')]:.3f}, P(real)={probs[CLASSES.index('real')]:.3f})")
    print(f"Overlay saved -> {args.out}  ({Path(args.out).resolve()})")


if __name__ == "__main__":
    main()
