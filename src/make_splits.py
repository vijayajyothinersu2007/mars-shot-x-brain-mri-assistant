"""Create stratified 70/15/15 split CSVs when they are missing or empty."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "Mars-Shot-X-Dataset--main" / "Training"
OUT_DIR = PROJECT_ROOT / "splits"
CLASSES = ("glioma", "meningioma", "notumor", "pituitary")
SEED = 42
FIELDS = ("image_path", "label", "abnormal_flag")


def split_files_nonempty() -> bool:
    for name in ("train.csv", "val.csv", "test_unseen.csv"):
        path = OUT_DIR / name
        if not path.is_file():
            return False
        with path.open("r", encoding="utf-8-sig") as handle:
            if sum(1 for _ in handle) <= 1:
                return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not args.force and split_files_nonempty():
        print("Non-empty split CSVs already exist; no changes made.")
        return
    if not DATA_DIR.is_dir():
        raise FileNotFoundError(f"Raw dataset directory not found: {DATA_DIR}")

    rows = []
    for label in CLASSES:
        folder = DATA_DIR / label
        if not folder.is_dir():
            raise FileNotFoundError(f"Class directory not found: {folder}")
        for image_path in sorted(folder.glob("*.jpg")):
            rows.append(
                {
                    "image_path": image_path.relative_to(PROJECT_ROOT).as_posix(),
                    "label": label,
                    "abnormal_flag": 0 if label == "notumor" else 1,
                }
            )

    rng = random.Random(SEED)
    train_rows, val_rows, test_rows = [], [], []
    for label in CLASSES:
        items = [row for row in rows if row["label"] == label]
        rng.shuffle(items)
        n_train = int(0.70 * len(items))
        n_val = int(0.15 * len(items))
        train_rows.extend(items[:n_train])
        val_rows.extend(items[n_train : n_train + n_val])
        test_rows.extend(items[n_train + n_val :])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, split_rows in (
        ("train.csv", train_rows),
        ("val.csv", val_rows),
        ("test_unseen.csv", test_rows),
    ):
        with (OUT_DIR / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(split_rows)

    print(
        f"Total: {len(rows)} | train: {len(train_rows)} | "
        f"val: {len(val_rows)} | test_unseen: {len(test_rows)}"
    )


if __name__ == "__main__":
    main()
