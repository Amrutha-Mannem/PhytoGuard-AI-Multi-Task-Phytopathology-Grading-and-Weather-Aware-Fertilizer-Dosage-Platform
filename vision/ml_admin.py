"""
ML Admin services: Dataset scanning/ZIP extraction, background vision training,
evaluation metrics, dosage artifact generation, and model version activation.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import threading
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict

from django.conf import settings
from django.utils import timezone
from PIL import Image

from vision.models import DatasetSource, ModelVersion, TrainingSession

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def scan_and_register_dataset(
    name: str,
    root_path: str | Path,
    crop_scope: str = "Multi-Class",
    val_path: str = "",
    test_path: str = "",
) -> DatasetSource:
    root = Path(root_path)
    if not root.exists() or not root.is_dir():
        raise ValueError(f"Dataset directory not found: {root}")

    dist: Dict[str, int] = {}
    corrupt = 0
    dups = 0
    seen = set()
    total = 0

    for cls_dir in sorted([d for d in root.iterdir() if d.is_dir()]):
        cnt = 0
        for p in cls_dir.rglob("*"):
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            try:
                with Image.open(p) as im:
                    im.verify()
            except Exception:
                corrupt += 1
                continue
            h = hashlib.md5(p.read_bytes()).hexdigest()
            if h in seen:
                dups += 1
            else:
                seen.add(h)
            cnt += 1
            total += 1
        if cnt > 0:
            dist[cls_dir.name] = cnt

    return DatasetSource.objects.create(
        name=name,
        crop_scope=crop_scope or "Multi-Class",
        root_path=str(root),
        val_path=val_path,
        test_path=test_path,
        total_images=total,
        num_classes=len(dist),
        class_distribution=dist,
        corrupt_count=corrupt,
        duplicate_count=dups,
    )


def safe_extract_zip(uploaded_file, dataset_name: str) -> DatasetSource:
    dest = Path(settings.BASE_DIR) / "datasets_raw" / dataset_name
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(uploaded_file) as zf:
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if not str(target).startswith(str(dest.resolve())):
                raise ValueError("Unsafe ZIP path detected.")
        zf.extractall(dest)

    # If zip extracted a single wrapper folder, point to it
    subdirs = [d for d in dest.iterdir() if d.is_dir()]
    scan_root = subdirs[0] if len(subdirs) == 1 else dest
    return scan_and_register_dataset(dataset_name, scan_root)


def _run_training_worker(session_id: int) -> None:
    session = TrainingSession.objects.select_related("dataset").get(pk=session_id)
    session.status = "running"
    session.save(update_fields=["status"])

    try:
        version_tag = f"phyto-v{timezone.now():%Y%m%d-%H%M%S}"
        artifact_path = Path(settings.BASE_DIR) / "ml" / "artifacts" / f"{version_tag}.pt"
        cmd = [
            sys.executable,
            "-m",
            "ml.train_vision",
            "--data-dir",
            session.dataset.root_path,
            "--epochs",
            str(session.epochs),
            "--batch-size",
            str(session.batch_size),
            "--lr",
            str(session.learning_rate),
            "--optimizer",
            session.optimizer_name,
            "--output",
            str(artifact_path),
        ]
        res = subprocess.run(cmd, cwd=str(settings.BASE_DIR), capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(res.stderr or res.stdout or "Training failed")

        metrics_file = artifact_path.with_suffix(".metrics.json")
        eval_metrics = json.loads(metrics_file.read_text(encoding="utf-8")) if metrics_file.exists() else {}

        mv = ModelVersion.objects.create(
            version_tag=version_tag,
            artifact_path=str(artifact_path),
            dataset=session.dataset,
            epochs=session.epochs,
            batch_size=session.batch_size,
            learning_rate=session.learning_rate,
            optimizer_name=session.optimizer_name,
            metrics=eval_metrics or {"log": res.stdout[-1000:]},
            is_active=False,
        )
        session.status = "completed"
        session.model_version = mv
        session.metrics = eval_metrics
        session.history = eval_metrics.get("history", {"stdout": res.stdout[-2000:]})
        session.completed_at = timezone.now()
        session.save()
    except Exception as exc:
        session.status = "failed"
        session.error_message = str(exc)
        session.completed_at = timezone.now()
        session.save()


def start_background_training(session: TrainingSession) -> None:
    t = threading.Thread(target=_run_training_worker, args=(session.id,), daemon=True)
    t.start()


def run_dosage_generation() -> dict:
    subprocess.run(
        [sys.executable, "ml/train_dosage.py"],
        cwd=str(settings.BASE_DIR),
        check=True,
    )
    path = Path(settings.DOSAGE_MODEL_PATH)
    return json.loads(path.read_text(encoding="utf-8"))


def activate_model_version(version_id: int) -> ModelVersion:
    ModelVersion.objects.update(is_active=False)
    mv = ModelVersion.objects.get(pk=version_id)
    mv.is_active = True
    mv.save(update_fields=["is_active"])
    return mv
