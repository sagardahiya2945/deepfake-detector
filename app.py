"""
app.py — Gradio demo: upload a photo, get a real/fake verdict.

Pipeline per upload:
  1. detect + crop the largest face (same FaceCropper as training prep),
  2. classify the crop with the trained checkpoint,
  3. show the verdict with a confidence %, the per-class probabilities,
     and a Grad-CAM overlay of the crop so the decision is explainable.

Runs standalone on the Dell (or anywhere the checkpoint + requirements
are present):

    python app.py --ckpt runs/b0_v1/best.pt
    -> opens a local web UI (default http://127.0.0.1:7860)

Honesty note shown in the UI itself: this is a student research model
trained on public benchmark data. Its confidence is NOT evidence about
any real person or image in the wild — detectors degrade sharply on
generators they were not trained on.
"""

from __future__ import annotations

import argparse

import gradio as gr
from PIL import Image

from detector_common import CLASSES, FAKE_IDX, REAL_IDX, FaceCropper, default_device, load_checkpoint
from gradcam import gradcam_overlay


def build_predict_fn(model, ckpt, device):
    img_size = ckpt.get("img_size", 224)
    classes = ckpt.get("classes", CLASSES)
    cropper = FaceCropper()

    def predict(image: Image.Image):
        if image is None:
            return "Upload an image first.", None, None
        face, _box = cropper.crop(image.convert("RGB"))
        if face is None:
            return "No face detected in that image — try a clearer, front-facing photo.", None, None

        overlay, pred, probs = gradcam_overlay(model, face, img_size, device)
        p_fake, p_real = float(probs[FAKE_IDX]), float(probs[REAL_IDX])
        verdict = "FAKE" if pred == FAKE_IDX else "REAL"
        confidence = max(p_fake, p_real) * 100
        text = (
            f"Verdict: {verdict}  ({confidence:.1f}% confidence)\n"
            f"P(fake) = {p_fake:.3f}   P(real) = {p_real:.3f}\n"
            "Research demo — not forensic evidence. Accuracy drops on unseen generators."
        )
        label_dict = {classes[FAKE_IDX]: p_fake, classes[REAL_IDX]: p_real}
        return text, label_dict, overlay

    return predict


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="runs/exp1/best.pt", help="checkpoint written by train.py")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="create a public Gradio link (off by default)")
    args = ap.parse_args()

    device = default_device()
    model, ckpt = load_checkpoint(args.ckpt, device)
    print(f"Loaded {args.ckpt} (arch={ckpt.get('arch')}, val AUC={ckpt.get('val_auc')}) on {device}")

    demo = gr.Interface(
        fn=build_predict_fn(model, ckpt, device),
        inputs=gr.Image(type="pil", label="Upload a face photo"),
        outputs=[
            gr.Textbox(label="Verdict", lines=4),
            gr.Label(num_top_classes=2, label="Class probabilities"),
            gr.Image(type="pil", label="Grad-CAM — where the model looked"),
        ],
        title="Deepfake Detector — real or fake?",
        description=(
            "Fine-tuned EfficientNet classifier for face images. Upload a photo; "
            "the largest face is cropped, classified, and explained with Grad-CAM."
        ),
    )
    demo.launch(server_name="127.0.0.1", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
