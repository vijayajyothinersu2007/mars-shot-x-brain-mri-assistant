"""Inspect the actual local dataset and split CSV files (read-only)."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any

import streamlit as st
from PIL import Image

from config.settings import (
    CLASS_KEYS,
    DATASET_ROOT,
    KEY_TO_DISPLAY,
    TEST_SPLIT_PATH,
    TRAIN_SPLIT_PATH,
    VAL_SPLIT_PATH,
)


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


@st.cache_data(show_spinner=False)
def scan_dataset_stats(dataset_root_str: str = str(DATASET_ROOT)) -> dict[str, Any]:
    """Count real image files on disk per class without modifying the dataset."""
    root = Path(dataset_root_str)
    if not root.is_dir():
        return {
            "available": False,
            "root": str(root),
            "counts": {},
            "total": 0,
            "extensions": {},
            "error": f"Dataset directory not found: {root}",
        }

    counts: dict[str, int] = {}
    ext_counter: Counter[str] = Counter()
    total = 0

    for key in CLASS_KEYS:
        folder = root / key
        if not folder.is_dir():
            counts[KEY_TO_DISPLAY[key]] = 0
            continue
        files = [
            p
            for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        for f in files:
            ext_counter[f.suffix.lower()] += 1
        counts[KEY_TO_DISPLAY[key]] = len(files)
        total += len(files)

    return {
        "available": total > 0,
        "root": str(root),
        "counts": counts,
        "total": total,
        "extensions": dict(ext_counter),
        "error": None if total > 0 else "No supported image files found in class folders.",
    }


@st.cache_data(show_spinner=False)
def get_split_counts() -> dict[str, dict[str, int]]:
    """Read actual class counts from train, validation, and test CSV splits."""
    splits: dict[str, dict[str, int]] = {}
    mapping = (
        ("Train", TRAIN_SPLIT_PATH),
        ("Validation", VAL_SPLIT_PATH),
        ("Test (Unseen)", TEST_SPLIT_PATH),
    )
    for split_label, csv_path in mapping:
        if not csv_path.is_file():
            continue
        try:
            counter: Counter[str] = Counter()
            with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    lbl = (row.get("label") or "").strip().lower()
                    if lbl in KEY_TO_DISPLAY:
                        counter[KEY_TO_DISPLAY[lbl]] += 1
            splits[split_label] = {
                KEY_TO_DISPLAY[k]: int(counter.get(KEY_TO_DISPLAY[k], 0))
                for k in CLASS_KEYS
            }
        except OSError:
            continue
    return splits


@st.cache_data(show_spinner=False)
def get_sample_image_paths(
    class_key: str,
    limit: int = 4,
    dataset_root_str: str = str(DATASET_ROOT),
) -> list[str]:
    """Return evenly spaced real sample image paths for a class folder."""
    folder = Path(dataset_root_str) / class_key
    if not folder.is_dir():
        return []
    files = sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not files:
        return []
    if len(files) <= limit:
        return [str(p) for p in files]
    step = max(1, len(files) // limit)
    selected = files[::step][:limit]
    return [str(p) for p in selected]


def load_sample_image_info(image_path: str) -> tuple[Image.Image | None, dict[str, Any]]:
    """Open a sample MRI image safely and return its metadata."""
    path = Path(image_path)
    try:
        with Image.open(path) as img:
            width, height = img.size
            mode = img.mode
            rgb = img.convert("RGB")
        return rgb, {
            "name": path.name,
            "width": width,
            "height": height,
            "mode": mode,
            "size_kb": round(path.stat().st_size / 1024, 1),
        }
    except Exception as exc:
        return None, {"name": path.name, "error": str(exc)}
