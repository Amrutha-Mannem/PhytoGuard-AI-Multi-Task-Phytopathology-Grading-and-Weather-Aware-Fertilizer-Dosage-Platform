"""
Dataset Builder for PhytoGuard AI (Do not train yet).
Downloads public sources, deduplicates, resizes to 256x256, caps at 2000,
drops <50, splits 70/15/15, keeps PlantSeg separate, and writes dataset_report.md.
"""

from __future__ import annotations

import hashlib
import os
import random
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "datasets_raw"
OUT_DIR = BASE_DIR / "dataset_processed"
PLANTSEG_DIR = BASE_DIR / "dataset_plantseg"
REPORT_PATH = BASE_DIR / "dataset_report.md"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def clone_if_missing(repo_url: str, target_dir: Path) -> bool:
    if target_dir.exists():
        return True
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(target_dir)],
            check=True,
            timeout=300,
        )
        return True
    except Exception as exc:
        print(f"Failed to clone {repo_url}: {exc}")
        return False


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLANTSEG_DIR.mkdir(parents=True, exist_ok=True)

    source_notes: List[str] = []

    # 1. PlantVillage (color only)
    pv_dir = RAW_DIR / "PlantVillage-Dataset"
    if clone_if_missing("https://github.com/spMohanty/PlantVillage-Dataset.git", pv_dir):
        source_notes.append("- **PlantVillage-Dataset (color)**: Cloned")
    else:
        source_notes.append("- **PlantVillage-Dataset (color)**: Failed to clone")

    # 3. PlantDoc (test only)
    pd_dir = RAW_DIR / "PlantDoc-Dataset"
    if clone_if_missing("https://github.com/pratikkayal/PlantDoc-Dataset.git", pd_dir):
        source_notes.append("- **PlantDoc-Dataset (test only)**: Cloned")
    else:
        source_notes.append("- **PlantDoc-Dataset (test only)**: Failed to clone")

    # Note gated / external sources
    source_notes.append("- **Paddy Doctor (IEEE DataPort 10108)**: Requires IEEE login (skipped; download manually if needed)")
    source_notes.append("- **PlantSeg (Zenodo 13293891)**: Separate severity folder prepared at `dataset_plantseg/`")

    # Collect & deduplicate PlantVillage color images
    pv_color = pv_dir / "raw" / "color"
    class_files: Dict[str, List[Path]] = defaultdict(list)
    seen_hashes = set()
    corrupt_count = 0
    dup_count = 0

    if pv_color.exists():
        for cls_dir in sorted(pv_color.iterdir()):
            if not cls_dir.is_dir():
                continue
            label = cls_dir.name  # Already Crop___Disease format
            for p in cls_dir.iterdir():
                if p.suffix.lower() not in IMAGE_EXTS:
                    continue
                if not is_valid_image(p):
                    corrupt_count += 1
                    continue
                h = file_md5(p)
                if h in seen_hashes:
                    dup_count += 1
                    continue
                seen_hashes.add(h)
                class_files[label].append(p)

    # Cap at 2000, drop < 50, resize to 256x256, split 70/15/15
    random.seed(42)
    split_counts: Dict[str, Tuple[int, int, int]] = {}
    dropped_classes: List[str] = []

    for label, files in sorted(class_files.items()):
        if len(files) < 50:
            dropped_classes.append(f"{label} ({len(files)})")
            continue
        random.shuffle(files)
        files = files[:2000]
        n = len(files)
        n_train = int(0.70 * n)
        n_val = int(0.15 * n)
        splits = {
            "train": files[:n_train],
            "val": files[n_train : n_train + n_val],
            "test": files[n_train + n_val :],
        }
        for split_name, split_files in splits.items():
            dest_dir = OUT_DIR / split_name / label
            dest_dir.mkdir(parents=True, exist_ok=True)
            for idx, src in enumerate(split_files):
                with Image.open(src) as img:
                    img.convert("RGB").resize((256, 256)).save(dest_dir / f"{idx:05d}.jpg", quality=92)
        split_counts[label] = (len(splits["train"]), len(splits["val"]), len(splits["test"]))

    lines = [
        "# Dataset Build Report",
        "",
        "## Sources Status",
        *source_notes,
        "",
        f"- **Corrupt images removed**: {corrupt_count}",
        f"- **Duplicate images removed**: {dup_count}",
        f"- **Dropped classes (< 50 images)**: {', '.join(dropped_classes) if dropped_classes else 'None'}",
        "",
        "## Class Counts (70% Train / 15% Val / 15% Test, 256x256 RGB)",
        "",
        "| Class (`Crop___Disease`) | Train | Val | Test | Total |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for label, (tr, va, te) in split_counts.items():
        lines.append(f"| {label} | {tr} | {va} | {te} | {tr + va + te} |")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Dataset build complete. Report saved to {REPORT_PATH}")


if __name__ == "__main__":
    main()
