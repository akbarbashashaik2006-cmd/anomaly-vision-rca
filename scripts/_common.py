"""Shared helpers for the scripts: put backend/ on the import path and read the
train/hold-out splits that training recorded for every product."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import settings  # noqa: E402
from app.core.paths import model_dir, model_dirs, resolve_data_path  # noqa: E402


def dataset_path(rel: str) -> Path:
    """A path from train_info.json -> the image file (see app/core/paths.py)."""
    return resolve_data_path(rel)


def label_of(path: Path) -> str:
    return path.parent.name  # <product>/test/<defect_type>/<n>.png


def info_of(category: str) -> dict:
    return json.loads((model_dir(category) / "train_info.json").read_text())


def splits(category: str) -> dict[str, list[Path]]:
    info = info_of(category)
    return {k: [dataset_path(p) for p in info.get(k, [])]
            for k in ("classifier_train", "classifier_holdout", "good_tune", "good_holdout")}


def categories() -> list[str]:
    return sorted(model_dirs())


__all__ = ["ROOT", "settings", "dataset_path", "label_of", "info_of", "splits", "categories"]
