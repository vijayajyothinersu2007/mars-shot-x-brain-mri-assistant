"""Load and inspect the existing Keras classifier."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import streamlit as st
import tensorflow as tf

from config.settings import CLASS_MAP_PATH, MODEL_PATH


@dataclass(frozen=True)
class ModelContract:
    input_shape: tuple[int, int, int]
    output_size: int
    class_indices: dict[str, int]


def inspect_model(model: tf.keras.Model) -> ModelContract:
    """Return the verified input/output contract and class mapping."""
    shape = tuple(model.input_shape)
    if len(shape) != 4 or shape[0] is not None:
        raise ValueError(f"Unexpected model input shape: {shape}")
    input_shape = (int(shape[1]), int(shape[2]), int(shape[3]))
    output_shape = tuple(model.output_shape)
    output_size = int(output_shape[-1])
    if not CLASS_MAP_PATH.is_file():
        raise FileNotFoundError(f"Class mapping not found: {CLASS_MAP_PATH}")
    class_indices = json.loads(CLASS_MAP_PATH.read_text(encoding="utf-8"))
    if output_size != len(class_indices):
        raise ValueError(
            f"Model output size {output_size} does not match {len(class_indices)} "
            "class mappings."
        )
    return ModelContract(input_shape, output_size, class_indices)


def get_model_architecture_summary(
    model: tf.keras.Model,
    contract: ModelContract,
) -> dict[str, Any]:
    """Extract verified architecture metadata from the loaded Keras model."""
    layers_info: list[dict[str, Any]] = []
    backbone_name = "Custom CNN"
    for layer in model.layers:
        layer_type = layer.__class__.__name__
        if "mobilenet" in layer.name.lower():
            backbone_name = layer.name
        try:
            out_shape = str(getattr(layer, "output_shape", "—"))
        except Exception:
            out_shape = "—"
        cfg = {}
        try:
            cfg = layer.get_config()
        except Exception:
            cfg = {}
        detail = "—"
        if "activation" in cfg and cfg["activation"]:
            detail = f"activation={cfg['activation']}"
        elif "rate" in cfg:
            detail = f"rate={cfg['rate']}"
        elif "units" in cfg:
            detail = f"units={cfg['units']}"
        if layer_type == "Functional":
            detail = f"{len(getattr(layer, 'layers', []))} internal layers"
        layers_info.append(
            {
                "Layer": layer.name,
                "Type": layer_type,
                "Output Shape": out_shape,
                "Params": f"{layer.count_params():,}",
                "Trainable": "Yes" if layer.trainable else "No",
                "Details": detail,
            }
        )

    trainable_params = int(
        sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    )
    non_trainable_params = int(
        sum(tf.keras.backend.count_params(w) for w in model.non_trainable_weights)
    )
    output_activation = "unknown"
    try:
        output_activation = str(model.layers[-1].get_config().get("activation", "unknown"))
    except Exception:
        pass

    return {
        "model_file": MODEL_PATH.name,
        "backbone": backbone_name,
        "input_shape": f"(None, {contract.input_shape[0]}, {contract.input_shape[1]}, {contract.input_shape[2]})",
        "output_shape": f"(None, {contract.output_size})",
        "output_activation": output_activation,
        "preprocessing": "RGB → Bilinear resize 160×160 → MobileNetV2 preprocess_input ([-1, 1])",
        "total_params": int(model.count_params()),
        "trainable_params": trainable_params,
        "non_trainable_params": non_trainable_params,
        "layer_count": len(model.layers),
        "layers": layers_info,
        "class_indices": contract.class_indices,
    }


def load_model_artifact(
    model_path: Path = MODEL_PATH,
) -> tuple[tf.keras.Model, ModelContract]:
    """Load the existing checkpoint without retraining."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}. Place the existing "
            "Keras checkpoint at models/best_model.keras."
        )
    model = tf.keras.models.load_model(model_path, compile=False)
    return model, inspect_model(model)


@st.cache_resource(show_spinner=False)
def get_cached_model() -> tuple[tf.keras.Model | None, ModelContract | None, str | None]:
    """Load and cache the existing trained model once across all pages."""
    try:
        model, contract = load_model_artifact()
        return model, contract, None
    except Exception as exc:
        return None, None, str(exc)
