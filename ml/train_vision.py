"""
Training script for Multi-Task Phytopathology Vision Model.
Supports any folder-structured leaf dataset (e.g. C:\\Users\\manne\\OneDrive\\Desktop\\major_project).
"""

import argparse
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ml.model import MultiTaskPhytoNet, estimate_lesion_ratio, preprocess_image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class LeafFolderDataset(Dataset):
    def __init__(self, root_dir: Path) -> None:
        self.samples: List[Tuple[Path, int]] = []
        self.classes: List[str] = sorted([d.name for d in root_dir.iterdir() if d.is_dir()])
        if not self.classes:
            raise ValueError(f"No class subdirectories found in {root_dir}")

        for idx, cls_name in enumerate(self.classes):
            cls_dir = root_dir / cls_name
            for p in cls_dir.rglob("*"):
                if p.suffix.lower() in IMAGE_EXTS:
                    self.samples.append((p, idx))

        if not self.samples:
            raise ValueError(f"No images found in {root_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        img = Image.open(path).convert("RGB")
        x = preprocess_image(img, size=128).squeeze(0)
        lesion_pct = estimate_lesion_ratio(img) * 100.0
        return x, torch.tensor(label, dtype=torch.long), torch.tensor(lesion_pct, dtype=torch.float32)


def train(data_dir: Path, epochs: int, batch_size: int, lr: float, output_path: Path) -> None:
    dataset = LeafFolderDataset(data_dir)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = MultiTaskPhytoNet(num_classes=len(dataset.classes))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    ce_loss = nn.CrossEntropyLoss()
    reg_loss = nn.SmoothL1Loss()

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for x, y_cls, y_sev in loader:
            optimizer.zero_grad()
            logits, sev_pred = model(x)
            loss = ce_loss(logits, y_cls) + 0.05 * reg_loss(sev_pred, y_sev)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch}/{epochs} - Loss: {total_loss / max(1, len(loader)):.4f}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "classes": dataset.classes,
            "version": "phyto-trained-v1",
        },
        output_path,
    )
    print(f"Saved multi-task vision checkpoint to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Multi-Task Phytopathology Vision Model")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(r"C:\Users\manne\OneDrive\Desktop\major_project"),
        help="Path to class-organized leaf image dataset",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output", type=Path, default=Path("ml/artifacts/phyto_multitask.pt"))
    args = parser.parse_args()
    train(args.data_dir, args.epochs, args.batch_size, args.lr, args.output)
