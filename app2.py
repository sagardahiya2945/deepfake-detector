"""
app2.py — Gradio demo for Phase 2 (general AI-image detector).

Upload ANY image (not just a face) → the CLIP linear probe's verdict
(AI-GENERATED vs REAL with confidence), shown next to the zero-shot
CLIP score so the gap between "no training" and "trained head" is
visible on every prediction.

    python app2.py --head runs/phase2_clip/head.joblib
"""

from __future__ import annotations

import argparse

import joblib
import numpy as np
from PIL import Image

from phase2_common import ClipEncoder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default="runs/phase2_clip/head.joblib")
    ap.add_argument("--port", type=int, default=7861)
    args = ap.parse_args()

    import gradio as gr

    encoder = ClipEncoder()
    head = joblib.load(args.head)

    def predict(image: Image.Image):
        if image is None:
            return "Upload an image to begin.", None
        emb = encoder.embed_images([image])
        p_real = float(head.predict_proba(emb)[0, 1])
        p_fake_probe = 1.0 - p_real
        p_fake_zs = float(encoder.zero_shot_fake_prob([image])[0])
        verdict = "AI-GENERATED" if p_fake_probe >= 0.5 else "REAL"
        conf = max(p_fake_probe, p_real) * 100
        text = (
            f"## {verdict} — {conf:.1f}% confidence (linear probe)\n\n"
            f"- Probe P(AI-generated): **{p_fake_probe:.3f}**\n"
            f"- Zero-shot P(AI-generated): **{p_fake_zs:.3f}**\n\n"
            "_In-distribution caveat: the probe was trained on CIFAKE "
            "(Stable Diffusion vs CIFAR-10). Scores on other generators "
            "are indicative, not forensic._"
        )
        return text, {"AI-generated": p_fake_probe, "Real": p_real}

    demo = gr.Interface(
        fn=predict,
        inputs=gr.Image(type="pil", label="Image"),
        outputs=[gr.Markdown(), gr.Label(label="Probe probabilities")],
        title="AI-Image Detector — Phase 2 (CLIP)",
        description="General AI-generated image detection with a linear probe on frozen CLIP embeddings.",
    )
    demo.launch(server_port=args.port)


if __name__ == "__main__":
    main()
