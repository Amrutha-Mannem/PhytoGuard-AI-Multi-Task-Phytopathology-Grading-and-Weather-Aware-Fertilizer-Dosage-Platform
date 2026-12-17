"""
Vision inference & Grad-CAM service for LeafCapture instances.
"""

from __future__ import annotations

from io import BytesIO
from typing import Dict, List

import torch
import torch.nn.functional as F
from django.conf import settings
from django.core.files.base import ContentFile
from PIL import Image

from ml.model import (
    estimate_lesion_ratio,
    generate_gradcam_pair,
    load_or_create_model,
    preprocess_image,
)
from vision.models import LeafCapture, ModelVersion, PathologyPrediction
from vision.quality import assess_leaf_quality, segment_leaf_roi


def classify_severity_grade(score: float) -> str:
    if score >= settings.SEVERITY_ESCALATION_THRESHOLD:
        return "Severe"
    if score >= 25.0:
        return "Moderate"
    return "Mild"


def run_vision_pipeline(capture: LeafCapture) -> PathologyPrediction:
    """Run multi-task classification + severity grading + Grad-CAM on a LeafCapture."""
    active_mv = ModelVersion.objects.filter(is_active=True).first()
    model_path = active_mv.artifact_path if active_mv else settings.VISION_MODEL_PATH
    model, classes, version = load_or_create_model(model_path)

    with Image.open(capture.image.path) as pil_img:
        orig_rgb = pil_img.convert("RGB")
        roi_rgb, seg_used = segment_leaf_roi(orig_rgb)
        x = preprocess_image(roi_rgb, size=128)
        lesion_ratio = estimate_lesion_ratio(roi_rgb)

        with torch.no_grad():
            logits, sev_tensor = model(x)
            probs = F.softmax(logits, dim=-1)[0]

        k = min(3, len(classes))
        top_probs, top_idxs = torch.topk(probs, k=k)
        top_k: List[Dict[str, object]] = [
            {"class": classes[int(idx)], "confidence": round(float(prob) * 100.0, 2)}
            for prob, idx in zip(top_probs, top_idxs)
        ]

        best_idx = int(top_idxs[0])
        predicted_class = classes[best_idx]
        confidence = round(float(top_probs[0]) * 100.0, 2)

        # Combine model severity head with deterministic lesion ratio for stability
        raw_sev = float(sev_tensor[0].item())
        blended_sev = round(min(100.0, max(0.0, 0.4 * raw_sev + 0.6 * (lesion_ratio * 100.0))), 2)
        if "healthy" in predicted_class.lower() and lesion_ratio < 0.08:
            blended_sev = round(lesion_ratio * 100.0, 2)

        severity_grade = classify_severity_grade(blended_sev)

        # Run OpenCV quality gate
        q_report = assess_leaf_quality(orig_rgb)
        q_report["segmentation_used"] = seg_used
        capture.quality_report = q_report

        # Generate 3-panel Grad-CAM (standalone heatmap + combined overlay)
        heatmap_pil, gradcam_pil = generate_gradcam_pair(model, x, orig_rgb, best_idx)
        h_buf = BytesIO()
        heatmap_pil.save(h_buf, format="PNG")
        capture.heatmap_image.save(
            f"heatmap_{capture.id}.png", ContentFile(h_buf.getvalue()), save=False
        )
        buf = BytesIO()
        gradcam_pil.save(buf, format="PNG")
        capture.gradcam_image.save(
            f"gradcam_{capture.id}.png", ContentFile(buf.getvalue()), save=True
        )

    prediction = PathologyPrediction.objects.create(
        capture=capture,
        predicted_class=predicted_class,
        confidence=confidence,
        top_k_candidates=top_k,
        severity_score=blended_sev,
        severity_grade=severity_grade,
        lesion_ratio=round(lesion_ratio, 4),
        model_version=version,
    )
    return prediction
