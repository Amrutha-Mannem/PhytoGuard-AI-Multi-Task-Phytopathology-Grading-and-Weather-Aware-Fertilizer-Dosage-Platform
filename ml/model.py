"""
Multi-Task Phytopathology Vision Model (Disease Classification + Severity Regression)
with Grad-CAM heatmap generation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

DEFAULT_CLASSES = [
    "Rice_Bacterial_Leaf_Blight",
    "Rice_Brown_Spot",
    "Rice_Leaf_Smut",
    "Rice_Blast",
    "Tomato_Early_Blight",
    "Tomato_Late_Blight",
    "Healthy_Leaf",
]


class MultiTaskPhytoNet(nn.Module):
    """Lightweight multi-task CNN for crop/disease classification and severity (0-100%)."""

    def __init__(self, num_classes: int = len(DEFAULT_CLASSES)) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.class_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )
        self.severity_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.features(x)
        pooled = self.pool(feat)
        logits = self.class_head(pooled)
        severity = self.severity_head(pooled).squeeze(-1) * 100.0
        return logits, severity


def estimate_lesion_ratio(pil_img: Image.Image) -> float:
    """Estimate leaf lesion ratio (0.0 - 1.0) from HSV/RGB necrotic & chlorotic pixel ratios."""
    rgb = np.asarray(pil_img.convert("RGB").resize((128, 128)), dtype=np.float32) / 255.0
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    # Healthy green dominance vs brownish/yellowish lesion pixels
    healthy_green = (g > r * 1.05) & (g > b * 1.05) & (g > 0.2)
    lesion_mask = ((r > g * 0.95) & (r > 0.22) & (b < 0.45)) | ((r < 0.25) & (g < 0.22) & (b < 0.2))
    leaf_pixels = np.sum(healthy_green | lesion_mask) + 1e-6
    ratio = float(np.sum(lesion_mask) / leaf_pixels)
    return max(0.0, min(1.0, ratio))


def preprocess_image(pil_img: Image.Image, size: int = 128) -> torch.Tensor:
    img = pil_img.convert("RGB").resize((size, size))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return tensor


def generate_gradcam_overlay(
    model: MultiTaskPhytoNet,
    input_tensor: torch.Tensor,
    original_pil: Image.Image,
    target_class_idx: int,
) -> Image.Image:
    """Generate Grad-CAM heatmap overlay on the original leaf image."""
    model.eval()
    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []

    target_layer = model.features[-1]

    def fwd_hook(_module, _inp, out):
        activations.append(out.detach())

    def bwd_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    try:
        inp = input_tensor.clone().detach().requires_grad_(True)
        logits, _ = model(inp)
        score = logits[0, target_class_idx]
        model.zero_grad()
        score.backward()

        act = activations[0][0]  # (C, H, W)
        grad = gradients[0][0]   # (C, H, W)
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0))
        cam_np = cam.cpu().numpy()
        if cam_np.max() > 0:
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
    finally:
        h1.remove()
        h2.remove()

    # Resize CAM to original image size and apply jet-like colormap
    orig_rgb = original_pil.convert("RGB")
    w, h = orig_rgb.size
    cam_img = Image.fromarray((cam_np * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    heat = np.asarray(cam_img, dtype=np.float32) / 255.0

    # Simple jet-like RGB mapping: blue -> green -> yellow -> red
    r = np.clip(1.5 - np.abs(4.0 * heat - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * heat - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * heat - 1.0), 0.0, 1.0)
    heatmap_rgb = np.stack([r, g, b], axis=-1)

    orig_np = np.asarray(orig_rgb, dtype=np.float32) / 255.0
    blended = np.clip(0.58 * orig_np + 0.42 * heatmap_rgb, 0.0, 1.0)
    return Image.fromarray((blended * 255).astype(np.uint8))


def generate_gradcam_pair(
    model: MultiTaskPhytoNet,
    input_tensor: torch.Tensor,
    original_pil: Image.Image,
    target_class_idx: int,
) -> Tuple[Image.Image, Image.Image]:
    """Return (heatmap_only_pil, combined_overlay_pil) for 3-panel Grad-CAM explainability."""
    overlay = generate_gradcam_overlay(model, input_tensor, original_pil, target_class_idx)
    # Extract standalone heatmap by blending against neutral dark background
    model.eval()
    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []
    target_layer = model.features[-1]

    def fwd_hook(_m, _i, out):
        activations.append(out.detach())

    def bwd_hook(_m, _gi, go):
        gradients.append(go[0].detach())

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)
    try:
        inp = input_tensor.clone().detach().requires_grad_(True)
        logits, _ = model(inp)
        model.zero_grad()
        logits[0, target_class_idx].backward()
        act = activations[0][0]
        grad = gradients[0][0]
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    finally:
        h1.remove()
        h2.remove()

    w, h = original_pil.size
    heat = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0
    r = np.clip(1.5 - np.abs(4.0 * heat - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * heat - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * heat - 1.0), 0.0, 1.0)
    heatmap_pil = Image.fromarray((np.stack([r, g, b], axis=-1) * 255).astype(np.uint8))
    return heatmap_pil, overlay


def load_or_create_model(model_path: Path | str) -> Tuple[MultiTaskPhytoNet, List[str], str]:
    """Load trained checkpoint if available; otherwise return initialized seed model."""
    path = Path(model_path)
    if path.exists():
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        classes = checkpoint.get("classes", DEFAULT_CLASSES)
        model = MultiTaskPhytoNet(num_classes=len(classes))
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        return model, classes, checkpoint.get("version", "phyto-trained-v1")

    torch.manual_seed(42)
    model = MultiTaskPhytoNet(num_classes=len(DEFAULT_CLASSES))
    model.eval()
    return model, DEFAULT_CLASSES, "phyto-seed-v1"
