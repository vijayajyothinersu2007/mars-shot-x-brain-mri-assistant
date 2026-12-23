from pathlib import Path
import csv
import random

DATA_DIR = Path("Mars-Shot-X-Dataset--main")
OUT_DIR = Path("splits")
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
SEED = 42

rows = []
for label in CLASSES:
    folder = DATA_DIR / label
    for img_path in sorted(folder.glob("*.jpg")):
        rows.append({
            "image_path": str(img_path.as_posix()),
            "label": label,
            "abnormal_flag": 0 if label == "notumor" else 1,
        })

rng = random.Random(SEED)
train_rows, val_rows, test_rows = [], [], []

for label in CLASSES:
    items = [r for r in rows if r["label"] == label]
    rng.shuffle(items)
    n = len(items)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)
    train_rows.extend(items[:n_train])
    val_rows.extend(items[n_train:n_train + n_val])
    test_rows.extend(items[n_train + n_val:])

OUT_DIR.mkdir(parents=True, exist_ok=True)
for name, split_rows in [
    ("train.csv", train_rows),
    ("val.csv", val_rows),
    ("test_unseen.csv", test_rows),
]:
    with (OUT_DIR / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image_path", "label", "abnormal_flag"]
        )
        writer.writeheader()
        writer.writerows(split_rows)

print(
    f"Total: {len(rows)} | train: {len(train_rows)} | "
    f"val: {len(val_rows)} | test_unseen: {len(test_rows)}"
)
