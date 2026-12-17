"""
OpenCV Pre-Upload Leaf Quality Gate:
Checks blur (Laplacian variance), overexposure/glare, and low contrast/lighting.
"""

from __future__ import annotations

from typing import Dict, List

import cv2
import numpy as np
from PIL import Image


def assess_leaf_quality(pil_img: Image.Image) -> Dict[str, object]:
    """Run OpenCV quality checks on a leaf image before/alongside inference."""
    rgb = np.asarray(pil_img.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast_std = float(np.std(gray))
    glare_pct = float(np.mean(gray > 242) * 100.0)

    warnings: List[str] = []
    if blur_score < 45.0:
        warnings.append(f"Image may be blurry (Laplacian variance {blur_score:.1f} < 45). Hold camera steady.")
    if glare_pct > 12.0:
        warnings.append(f"High glare/overexposure ({glare_pct:.1f}% bright pixels). Avoid direct harsh sunlight.")
    if contrast_std < 22.0 or brightness < 40.0:
        warnings.append(f"Low contrast/lighting (brightness {brightness:.1f}, contrast {contrast_std:.1f}).")

    return {
        "passed": len(warnings) == 0,
        "blur_score": round(blur_score, 1),
        "glare_pct": round(glare_pct, 1),
        "contrast_std": round(contrast_std, 1),
        "brightness": round(brightness, 1),
        "warnings": warnings,
    }


def segment_leaf_roi(pil_img: Image.Image) -> tuple[Image.Image, bool]:
    """
    HSV color-space leaf segmentation (green/yellow-brown leaf thresholding +
    morphological open/close + largest contour crop). Falls back to full image if
    segmented region is too small (<15% of frame).
    """
    rgb = np.asarray(pil_img.convert("RGB"))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    # Cover healthy green (H: 25-95) and diseased yellow/brown (H: 10-30)
    mask = cv2.inRange(hsv, np.array([10, 25, 25]), np.array([95, 255, 255]))
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return pil_img, False

    largest = max(contours, key=cv2.contourArea)
    h_img, w_img = rgb.shape[:2]
    if cv2.contourArea(largest) < 0.15 * (h_img * w_img):
        return pil_img, False

    x, y, w, h = cv2.boundingRect(largest)
    cropped = rgb[y : y + h, x : x + w]
    return Image.fromarray(cropped), True
