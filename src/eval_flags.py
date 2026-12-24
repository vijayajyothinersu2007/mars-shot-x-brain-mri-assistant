"""Evaluate a saved checkpoint on validation or explicit test data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from common import PROJECT_ROOT, load_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a saved MRI model.")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/best_model.keras"),
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=160)
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def make_dataset(
    rows: list[dict], labels: list[str], class_indices: dict[str, int], *, img_size: int, batch_size: int
) -> tf.data.Dataset:
    paths = [str(row["image_path"]) for row in rows]
    targets = [class_indices[row["label"]] for row in rows]

    def decode(path: tf.Tensor, target: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        image = tf.io.read_file(path)
        image = tf.image.decode_jpeg(image, channels=3)
        image = tf.image.resize(image, (img_size, img_size))
        image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
        return tf.ensure_shape(image, (img_size, img_size, 3)), target

    dataset = tf.data.Dataset.from_tensor_slices((paths, targets))
    dataset = dataset.map(decode, num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def save_confusion_matrix(
    matrix: np.ndarray,
    labels: list[str],
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    ticks = np.arange(len(labels))
    axis.set_xticks(ticks, labels=labels, rotation=45, ha="right")
    axis.set_yticks(ticks, labels=labels)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title("Confusion Matrix")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    checkpoint = resolve_path(args.checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    class_map_path = checkpoint.parent / "class_indices.json"
    if not class_map_path.is_file():
        raise FileNotFoundError(f"Class mapping not found: {class_map_path}")
    class_indices = json.loads(class_map_path.read_text(encoding="utf-8"))
    labels = sorted(class_indices, key=class_indices.get)

    split_name = "val" if args.split == "val" else "test_unseen"
    split_path = PROJECT_ROOT / "splits" / f"{split_name}.csv"
    rows = load_split(split_path)
    dataset = make_dataset(
        rows,
        labels,
        class_indices,
        img_size=args.img_size,
        batch_size=args.batch_size,
    )

    model = tf.keras.models.load_model(checkpoint, compile=False)
    probabilities = model.predict(dataset, verbose=0)
    predicted_indices = np.argmax(probabilities, axis=1)
    true_indices = np.array([class_indices[row["label"]] for row in rows])
    predicted_labels = [labels[index] for index in predicted_indices]
    true_labels = [labels[index] for index in true_indices]

    report = classification_report(
        true_labels,
        predicted_labels,
        labels=labels,
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(true_indices, predicted_indices, labels=list(range(len(labels))))
    macro_f1 = float(report["macro avg"]["f1-score"])
    weighted_f1 = float(report["weighted avg"]["f1-score"])

    abnormal_true = np.array([row["abnormal_flag"] for row in rows])
    abnormal_pred = np.array([0 if label == "notumor" else 1 for label in predicted_labels])
    abnormal_precision, abnormal_recall, abnormal_f1, _ = (
        precision_recall_fscore_support(
            abnormal_true,
            abnormal_pred,
            average="binary",
            pos_label=1,
            zero_division=0,
        )
    )
    abnormal_support = int(np.sum(abnormal_true == 1))

    metrics = {
        "split": args.split,
        "checkpoint": str(checkpoint),
        "class_indices": class_indices,
        "per_class": {
            label: {
                "precision": float(report[label]["precision"]),
                "recall": float(report[label]["recall"]),
                "f1": float(report[label]["f1-score"]),
                "support": int(report[label]["support"]),
            }
            for label in labels
        },
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "confusion_matrix": matrix.tolist(),
        "binary_abnormal_flag": {
            "precision": float(abnormal_precision),
            "recall": float(abnormal_recall),
            "f1": float(abnormal_f1),
            "support": int(abnormal_support),
        },
    }

    out_dir = resolve_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / f"metrics_{args.split}.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_confusion_matrix(
        matrix,
        labels,
        out_dir / f"confusion_matrix_{args.split}.png",
    )
    print(f"Metrics saved to: {metrics_path}")


if __name__ == "__main__":
    main()
