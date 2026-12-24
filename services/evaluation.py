"""Evaluate the actual held-out test split with the trained model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from config.settings import (
    AUDIT_REPORT_PATH,
    CLASS_KEYS,
    CLASS_NAMES,
    TEST_METRICS_PATH,
    TEST_SPLIT_PATH,
    TRAINING_HISTORY_PATH,
    VAL_METRICS_PATH,
)
from src.common import load_split


def load_saved_json(path: Path) -> dict[str, Any] | None:
    """Safely load a JSON artifact if it exists and is valid."""
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def load_saved_test_metrics(path: Path = TEST_METRICS_PATH) -> dict[str, Any] | None:
    """Load an existing actual test report, if present."""
    return load_saved_json(path)


def load_saved_val_metrics(path: Path = VAL_METRICS_PATH) -> dict[str, Any] | None:
    """Load an existing actual validation report, if present."""
    return load_saved_json(path)


def load_training_history(path: Path = TRAINING_HISTORY_PATH) -> dict[str, Any] | None:
    """Load the actual training history JSON produced during model training."""
    return load_saved_json(path)


def load_audit_report(path: Path = AUDIT_REPORT_PATH) -> dict[str, Any] | None:
    """Load the actual dataset/split audit JSON if present."""
    return load_saved_json(path)


def compute_binary_flag_metrics_from_matrix(matrix: list[list[int]]) -> dict[str, Any] | None:
    """Derive exact binary abnormal-flagging metrics from the 4x4 confusion matrix.

    Mapping: notumor (index 2) -> 0 (Not Flagged);
    glioma (0), meningioma (1), pituitary (3) -> 1 (Potentially Abnormal).
    """
    if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
        return None
    notumor_idx = CLASS_KEYS.index("notumor")
    abnormal_indices = [i for i in range(4) if i != notumor_idx]

    tn = int(matrix[notumor_idx][notumor_idx])
    fp = int(sum(matrix[notumor_idx][j] for j in abnormal_indices))
    fn = int(sum(matrix[i][notumor_idx] for i in abnormal_indices))
    tp = int(sum(matrix[i][j] for i in abnormal_indices for j in abnormal_indices))
    total = tp + fp + fn + tn
    if total <= 0:
        return None

    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "total_images": total,
        "correctly_flagged_tp": tp,
        "incorrectly_flagged_fp": fp,
        "missed_abnormal_fn": fn,
        "correctly_unflagged_tn": tn,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "support": tp + fn,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "labels": ["Not Flagged (0)", "Potentially Abnormal (1)"],
    }


def normalize_saved_metrics(metrics: dict[str, Any] | None) -> dict[str, Any] | None:
    """Normalize saved test/validation JSON reports into a uniform UI dict."""
    if not metrics:
        return None
    matrix = metrics.get("confusion_matrix")
    raw_per_class = metrics.get("per_class")
    if not matrix or not raw_per_class:
        return None

    total = sum(sum(int(v) for v in row) for row in matrix)
    if total <= 0:
        return None
    correct = sum(int(matrix[i][i]) for i in range(len(matrix)))

    per_class: dict[str, dict[str, Any]] = {}
    for display_name, key in zip(CLASS_NAMES, CLASS_KEYS):
        entry = raw_per_class.get(key) or raw_per_class.get(display_name)
        if not entry:
            continue
        per_class[display_name] = {
            "precision": float(entry["precision"]),
            "recall": float(entry["recall"]),
            "f1": float(entry["f1"]),
            "support": int(entry["support"]),
        }

    weighted_precision = (
        sum(item["precision"] * item["support"] for item in per_class.values()) / total
        if per_class
        else 0.0
    )
    weighted_recall = (
        sum(item["recall"] * item["support"] for item in per_class.values()) / total
        if per_class
        else 0.0
    )
    macro_f1 = float(metrics.get("macro_f1", 0.0))
    weighted_f1 = float(metrics.get("weighted_f1", metrics.get("f1", 0.0)))

    return {
        "accuracy": float(metrics.get("accuracy", correct / total)),
        "precision": float(metrics.get("precision", weighted_precision)),
        "recall": float(metrics.get("recall", weighted_recall)),
        "f1": float(metrics.get("f1", weighted_f1)),
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "confusion_matrix": matrix,
        "per_class": per_class,
        "test_samples": int(metrics.get("test_samples", total)),
        "binary_abnormal_flag": metrics.get("binary_abnormal_flag")
        or compute_binary_flag_metrics_from_matrix(matrix),
    }


def evaluate_test_split(
    model: tf.keras.Model,
    class_indices: dict[str, int],
    input_shape: tuple[int, int, int],
    split_path: Path = TEST_SPLIT_PATH,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Calculate metrics using the held-out test CSV and existing model."""
    rows = load_split(split_path)
    true_indices = np.array([class_indices[row["label"]] for row in rows])
    probabilities = []
    for start in range(0, len(rows), batch_size):
        batch = []
        for row in rows[start : start + batch_size]:
            array = tf.io.read_file(str(row["image_path"]))
            array = tf.image.decode_jpeg(array, channels=3)
            array = tf.image.resize(
                array,
                (input_shape[0], input_shape[1]),
                method="bilinear",
            )
            batch.append(
                tf.keras.applications.mobilenet_v2.preprocess_input(array)
            )
        probabilities.append(model.predict(np.stack(batch), verbose=0))
    predicted_indices = np.argmax(np.concatenate(probabilities), axis=1)
    labels = [class_indices[key] for key in CLASS_KEYS]
    report = classification_report(
        true_indices,
        predicted_indices,
        labels=labels,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_indices,
        predicted_indices,
        average="weighted",
        zero_division=0,
    )
    matrix = confusion_matrix(true_indices, predicted_indices, labels=labels)
    return {
        "accuracy": float(accuracy_score(true_indices, predicted_indices)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "confusion_matrix": matrix.tolist(),
        "per_class": {
            name: {
                "precision": float(report[name]["precision"]),
                "recall": float(report[name]["recall"]),
                "f1": float(report[name]["f1-score"]),
                "support": int(report[name]["support"]),
            }
            for name in CLASS_NAMES
        },
        "test_samples": len(rows),
        "binary_abnormal_flag": compute_binary_flag_metrics_from_matrix(matrix.tolist()),
    }
