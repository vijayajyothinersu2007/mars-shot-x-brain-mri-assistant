"""Shared, filesystem-safe helpers for split and image handling."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATASET_ROOT = PROJECT_ROOT / "Mars-Shot-X-Dataset--main" / "Training"
SPLIT_DIR = PROJECT_ROOT / "splits"
CLASSES = ("glioma", "meningioma", "notumor", "pituitary")
REQUIRED_COLUMNS = ("image_path", "label", "abnormal_flag")


def resolve_image_path(image_path: str | Path) -> Path:
    """Resolve a CSV image path relative to the project root."""
    path = Path(image_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def load_split(csv_path: str | Path) -> list[dict[str, Any]]:
    """Load and validate one split CSV without changing it."""
    path = Path(csv_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"Split CSV not found: {path}")

    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = tuple(reader.fieldnames or ())
        missing = set(REQUIRED_COLUMNS) - set(fields)
        if missing:
            raise ValueError(
                f"{path} is missing required columns: {', '.join(sorted(missing))}"
            )
        rows = list(reader)

    if not rows:
        raise ValueError(f"Split CSV has no data rows: {path}")

    validated: list[dict[str, Any]] = []
    for row_number, row in enumerate(rows, start=2):
        label = (row["label"] or "").strip()
        if label not in CLASSES:
            raise ValueError(
                f"{path}:{row_number} has unknown label {label!r}; "
                f"expected one of {CLASSES}"
            )
        try:
            abnormal_flag = int(row["abnormal_flag"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{path}:{row_number} has invalid abnormal_flag "
                f"{row['abnormal_flag']!r}"
            ) from exc
        if abnormal_flag not in (0, 1):
            raise ValueError(
                f"{path}:{row_number} abnormal_flag must be 0 or 1"
            )
        expected_flag = 0 if label == "notumor" else 1
        if abnormal_flag != expected_flag:
            raise ValueError(
                f"{path}:{row_number} label {label!r} requires "
                f"abnormal_flag={expected_flag}"
            )
        image_path = resolve_image_path(row["image_path"])
        validated.append(
            {
                "image_path": image_path,
                "label": label,
                "abnormal_flag": abnormal_flag,
            }
        )
    return validated


def validate_image_file(
    image_path: str | Path,
    *,
    max_bytes: int = 10 * 1024 * 1024,
    max_dimension: int = 4096,
) -> tuple[int, int]:
    """Validate a 2D JPG and return its width and height."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    if path.suffix.lower() not in (".jpg", ".jpeg"):
        raise ValueError(f"Only 2D JPG/JPEG input is accepted: {path}")
    size = path.stat().st_size
    if size > max_bytes:
        raise ValueError(
            f"Image exceeds the {max_bytes // (1024 * 1024)} MB limit: {path}"
        )
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError(f"Animated or multi-frame images are not accepted: {path}")
            if width > max_dimension or height > max_dimension:
                raise ValueError(
                    f"Image dimensions exceed {max_dimension}x{max_dimension}: {path}"
                )
            return width, height
    except OSError as exc:
        raise ValueError(f"Corrupted or unreadable JPG image: {path}") from exc


def validate_split_images(
    rows: list[dict[str, Any]],
    *,
    max_bytes: int = 10 * 1024 * 1024,
    max_dimension: int = 4096,
) -> None:
    """Validate every image referenced by a split, with explicit errors."""
    for row in rows:
        validate_image_file(
            row["image_path"],
            max_bytes=max_bytes,
            max_dimension=max_dimension,
        )


def class_balance(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Return class counts in stable class order."""
    counts = Counter(row["label"] for row in rows)
    return {label: int(counts.get(label, 0)) for label in CLASSES}


def normalized_identity(path: str | Path) -> str:
    """Return a case-insensitive normalized path identity."""
    return resolve_image_path(path).as_posix().casefold()


def is_relative_to(path: Path, parent: Path) -> bool:
    """Cross-version-safe check for whether path is under parent."""
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False
