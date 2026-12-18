"""
Multi-Task Phytopathology Vision Model (Disease Classification + Severity Regression)
with Grad-CAM heatmap generation.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

DEFAULT_CLASSES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Background_without_leaves",
    "Blueberry___healthy",
    "Cherry___healthy",
    "Cherry___Powdery_mildew",
    "Corn___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn___Common_rust",
    "Corn___healthy",
    "Corn___Northern_Leaf_Blight",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___healthy",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___healthy",
    "Potato___Late_blight",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___healthy",
    "Strawberry___Leaf_scorch",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___healthy",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
]


class MultiTaskPhytoNet(nn.Module):
    """Multi-task CNN for 39-class crop/disease classification and severity (0-100%)."""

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
    """Estimate leaf lesion ratio (0.0 - 1.0) from RGB necrotic & chlorotic pixel ratios."""
    rgb = np.asarray(pil_img.convert("RGB").resize((128, 128)), dtype=np.float32) / 255.0
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    healthy_green = (g > r * 1.05) & (g > b * 1.05) & (g > 0.2)
    lesion_mask = ((r > g * 0.95) & (r > 0.22) & (b < 0.45)) | ((r < 0.25) & (g < 0.22) & (b < 0.2))
    leaf_pixels = np.sum(healthy_green | lesion_mask) + 1e-6
    ratio = float(np.sum(lesion_mask) / leaf_pixels)
    return max(0.0, min(1.0, ratio))


def preprocess_image(pil_img: Image.Image, size: int = 128) -> torch.Tensor:
    img = pil_img.convert("RGB").resize((size, size))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def _compute_gradcam_map(
    model: MultiTaskPhytoNet,
    input_tensor: torch.Tensor,
    target_class_idx: int,
) -> np.ndarray:
    """Compute normalized 2D Grad-CAM activation map for target_class_idx."""
    model.eval()
    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []
    target_layer = model.features[-1]

    h1 = target_layer.register_forward_hook(lambda _m, _i, out: activations.append(out.detach()))
    h2 = target_layer.register_full_backward_hook(lambda _m, _gi, go: gradients.append(go[0].detach()))

    try:
        inp = input_tensor.clone().detach().requires_grad_(True)
        logits, _ = model(inp)
        model.zero_grad()
        logits[0, target_class_idx].backward()

        act = activations[0][0]
        grad = gradients[0][0]
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam_np = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
        if cam_np.max() > 0:
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
        return cam_np
    finally:
        h1.remove()
        h2.remove()


def _cam_to_rgb(cam_np: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    cam_img = Image.fromarray((cam_np * 255).astype(np.uint8)).resize(size, Image.BILINEAR)
    heat = np.asarray(cam_img, dtype=np.float32) / 255.0
    r = np.clip(1.5 - np.abs(4.0 * heat - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * heat - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * heat - 1.0), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def generate_gradcam_overlay(
    model: MultiTaskPhytoNet,
    input_tensor: torch.Tensor,
    original_pil: Image.Image,
    target_class_idx: int,
) -> Image.Image:
    """Generate Grad-CAM heatmap overlay on the original leaf image."""
    orig_rgb = original_pil.convert("RGB")
    cam_np = _compute_gradcam_map(model, input_tensor, target_class_idx)
    heatmap_rgb = _cam_to_rgb(cam_np, orig_rgb.size)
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
    orig_rgb = original_pil.convert("RGB")
    cam_np = _compute_gradcam_map(model, input_tensor, target_class_idx)
    heatmap_rgb = _cam_to_rgb(cam_np, orig_rgb.size)
    orig_np = np.asarray(orig_rgb, dtype=np.float32) / 255.0
    heatmap_pil = Image.fromarray((heatmap_rgb * 255).astype(np.uint8))
    overlay_pil = Image.fromarray((np.clip(0.58 * orig_np + 0.42 * heatmap_rgb, 0.0, 1.0) * 255).astype(np.uint8))
    return heatmap_pil, overlay_pil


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
