"""Run real model inference, abnormal slice flagging, and output-grounded summaries."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import tensorflow as tf

from config.settings import KEY_TO_DISPLAY


@dataclass(frozen=True)
class PredictionResult:
    predicted_label: str
    confidence: float
    probabilities: dict[str, float]
    abnormal_flag: int
    flag_status: str
    flag_reason: str
    summary: str


def build_flag_details(
    predicted_key: str,
    predicted_label: str,
    confidence: float,
) -> tuple[int, str, str]:
    """Derive classification-based abnormal flag status and reason."""
    if predicted_key == "notumor":
        return (
            0,
            "Not Flagged",
            f"Predicted class '{predicted_label}' ({confidence:.2%}) maps to the non-tumor "
            "dataset category (classification-derived; not clinical confirmation).",
        )
    return (
        1,
        "Potentially Abnormal",
        f"Predicted class '{predicted_label}' ({confidence:.2%}) maps to a tumor-related "
        "dataset category (classification-derived flag; not pixel-level localization or "
        "clinical confirmation).",
    )


def build_radiologist_summary(
    *,
    image_id: str,
    predicted_label: str,
    confidence: float,
    flag_status: str,
) -> str:
    """Generate a short, output-grounded radiologist summary without invented findings."""
    if flag_status == "Potentially Abnormal":
        interpretation = (
            f"Model output assigns the highest score to {predicted_label} ({confidence:.2%}) "
            "and flags this 2D slice as Potentially Abnormal based on class mapping. "
            "Tumor size, anatomical location, and clinical severity are unavailable from "
            "this 2D image-level classifier."
        )
    else:
        interpretation = (
            f"Model output assigns the highest score to {predicted_label} ({confidence:.2%}) "
            "and leaves this 2D slice Not Flagged based on class mapping. "
            "This does not rule out pathology, and regional or volumetric details are unavailable."
        )

    return (
        f"Image ID: {image_id} | Predicted Class: {predicted_label} | "
        f"Confidence: {confidence:.2%} | Flag Status: {flag_status}. "
        f"{interpretation} "
        "Cautious Note: This is an AI-assisted experimental prediction, not a medical "
        "diagnosis; a qualified radiologist must review the MRI and make the final decision."
    )


def predict_image(
    model: tf.keras.Model,
    image_tensor: tf.Tensor,
    class_indices: dict[str, int],
    image_id: str = "uploaded.jpg",
) -> PredictionResult:
    """Run inference and map the model's exact output indices."""
    probabilities = model.predict(image_tensor, verbose=0)[0]
    if probabilities.shape != (len(class_indices),):
        raise ValueError(
            f"Unexpected probability shape {probabilities.shape}; "
            f"expected ({len(class_indices)},)."
        )
    index_to_key = {index: key for key, index in class_indices.items()}
    output = {
        KEY_TO_DISPLAY[index_to_key[index]]: float(probabilities[index])
        for index in range(len(class_indices))
    }
    predicted_index = int(np.argmax(probabilities))
    predicted_key = index_to_key[predicted_index]
    predicted_label = KEY_TO_DISPLAY[predicted_key]
    confidence = float(probabilities[predicted_index])
    abnormal_flag, flag_status, flag_reason = build_flag_details(
        predicted_key, predicted_label, confidence
    )
    summary = build_radiologist_summary(
        image_id=image_id,
        predicted_label=predicted_label,
        confidence=confidence,
        flag_status=flag_status,
    )
    return PredictionResult(
        predicted_label=predicted_label,
        confidence=confidence,
        probabilities=output,
        abnormal_flag=abnormal_flag,
        flag_status=flag_status,
        flag_reason=flag_reason,
        summary=summary,
    )
