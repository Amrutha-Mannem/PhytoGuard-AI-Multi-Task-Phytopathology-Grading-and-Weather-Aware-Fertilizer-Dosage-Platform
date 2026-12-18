"""
Training script for Multi-Task Phytopathology Vision Model.
Supports any folder-structured leaf dataset with 85/15 train/val split,
per-epoch loss/accuracy tracking, and scikit-learn evaluation metrics.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset, Subset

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
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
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


def train(
    data_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    output_path: Path,
    optimizer_name: str = "Adam",
) -> Dict[str, object]:
    dataset = LeafFolderDataset(data_dir)
    n_total = len(dataset)
    rng = np.random.default_rng(42)
    indices = rng.permutation(n_total).tolist()
    val_size = max(1, int(0.15 * n_total)) if n_total >= 10 else max(1, n_total // 5)
    val_idx = indices[:val_size]
    train_idx = indices[val_size:] if len(indices) > val_size else indices

    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=batch_size, shuffle=False)

    model = MultiTaskPhytoNet(num_classes=len(dataset.classes))
    if optimizer_name.lower() == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    ce_loss = nn.CrossEntropyLoss()
    reg_loss = nn.SmoothL1Loss()

    history = {"epochs": [], "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = -1.0
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, tr_correct, tr_seen = 0.0, 0, 0
        for x, y_cls, y_sev in train_loader:
            optimizer.zero_grad()
            logits, sev_pred = model(x)
            loss = ce_loss(logits, y_cls) + 0.05 * reg_loss(sev_pred, y_sev)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item()
            tr_correct += int((logits.argmax(dim=-1) == y_cls).sum().item())
            tr_seen += int(y_cls.size(0))

        model.eval()
        va_loss, y_true, y_pred = 0.0, [], []
        with torch.no_grad():
            for x, y_cls, y_sev in val_loader:
                logits, sev_pred = model(x)
                loss = ce_loss(logits, y_cls) + 0.05 * reg_loss(sev_pred, y_sev)
                va_loss += loss.item()
                y_true.extend(y_cls.tolist())
                y_pred.extend(logits.argmax(dim=-1).tolist())

        t_loss = round(tr_loss / max(1, len(train_loader)), 4)
        v_loss = round(va_loss / max(1, len(val_loader)), 4)
        t_acc = round(100.0 * tr_correct / max(1, tr_seen), 2)
        v_acc = round(100.0 * accuracy_score(y_true, y_pred), 2) if y_true else 0.0

        history["epochs"].append(epoch)
        history["train_loss"].append(t_loss)
        history["val_loss"].append(v_loss)
        history["train_acc"].append(t_acc)
        history["val_acc"].append(v_acc)
        print(f"Epoch {epoch}/{epochs} - Train Loss: {t_loss:.4f} | Val Loss: {v_loss:.4f} | Train Acc: {t_acc:.2f}% | Val Acc: {v_acc:.2f}%", flush=True)

        if v_acc >= best_val_acc:
            best_val_acc = v_acc
            prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
            cm = confusion_matrix(y_true, y_pred, labels=list(range(len(dataset.classes)))).tolist()
            metrics = {
                "accuracy": v_acc,
                "precision_macro": round(100.0 * float(prec), 2),
                "recall_macro": round(100.0 * float(rec), 2),
                "f1_macro": round(100.0 * float(f1), 2),
                "val_samples": len(y_true),
                "train_samples": len(train_idx),
                "classes": dataset.classes,
                "confusion_matrix": cm,
                "history": history,
            }
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "classes": dataset.classes,
                    "version": output_path.stem,
                },
                output_path,
            )
            output_path.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    metrics["history"] = history
    output_path.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved best multi-task vision checkpoint to {output_path} (Best Val Acc: {best_val_acc:.2f}%)")
    return metrics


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
    parser.add_argument("--optimizer", type=str, default="Adam")
    parser.add_argument("--output", type=Path, default=Path("ml/artifacts/phyto_multitask.pt"))
    args = parser.parse_args()
    train(args.data_dir, args.epochs, args.batch_size, args.lr, args.output, optimizer_name=args.optimizer)
