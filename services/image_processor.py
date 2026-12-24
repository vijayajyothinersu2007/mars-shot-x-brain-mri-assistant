"""Validate and preprocess 2D JPG MRI uploads."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

from config.settings import MAX_IMAGE_DIMENSION, MAX_UPLOAD_BYTES


def validate_upload(
    uploaded_file: Any,
) -> tuple[Image.Image, tuple[int, int], bytes]:
    """Validate an uploaded JPG/JPEG and return a converted RGB image."""
    name = getattr(uploaded_file, "name", "") or ""
    if not name.lower().endswith((".jpg", ".jpeg")):
        raise ValueError("Only 2D JPG/JPEG input is accepted.")
    size = getattr(uploaded_file, "size", 0) or 0
    if size == 0:
        raise ValueError("Uploaded file is empty.")
    if size > MAX_UPLOAD_BYTES:
        raise ValueError("Image exceeds the 10 MB upload limit.")
    data = uploaded_file.getvalue()
    if not data:
        raise ValueError("Uploaded file contains no readable data.")
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.verify()
        with Image.open(io.BytesIO(data)) as image:
            if image.format and image.format.upper() not in ("JPEG", "MPO"):
                raise ValueError(
                    f"Unsupported image content format ({image.format}). Please upload a valid JPG/JPEG image."
                )
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Animated or multi-frame images are not accepted.")
            width, height = image.size
            if width <= 0 or height <= 0:
                raise ValueError("Invalid image dimensions.")
            if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
                raise ValueError("Image dimensions exceed 4096x4096 pixels.")
            converted = image.convert("RGB")
            return converted, (width, height), data
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise ValueError("Corrupted or unreadable JPG image.") from exc


def preprocess_image(
    image: Image.Image | bytes,
    input_shape: tuple[int, int, int],
) -> tf.Tensor:
    """Resize and apply the MobileNetV2 preprocessing used during training."""
    height, width = input_shape[:2]
    if isinstance(image, bytes):
        array = tf.image.decode_jpeg(image, channels=3)
    else:
        array = tf.convert_to_tensor(np.asarray(image, dtype=np.float32))
    array = tf.image.resize(array, (height, width), method="bilinear")
    array = tf.keras.applications.mobilenet_v2.preprocess_input(array)
    array = tf.ensure_shape(array, (height, width, 3))
    return tf.convert_to_tensor(array[tf.newaxis, ...], dtype=tf.float32)


def build_preprocessing_details(
    image: Image.Image,
    original_size: tuple[int, int],
    input_shape: tuple[int, int, int],
    tensor: tf.Tensor | None = None,
) -> tuple[Image.Image, dict[str, str]]:
    """Create a resized preview image and exact preprocessing summary."""
    height, width, channels = input_shape
    resized = image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
    tensor_range = "[-1.0, 1.0]"
    if tensor is not None:
        arr = tensor.numpy()
        tensor_range = f"[{float(arr.min()):.3f}, {float(arr.max()):.3f}]"
    details = {
        "Original size": f"{original_size[0]} × {original_size[1]} px",
        "Resized input": f"{width} × {height} px (bilinear)",
        "Color space": f"RGB ({channels} channels)",
        "Normalization": "MobileNetV2 preprocess_input ([-1, 1])",
        "Tensor shape": f"(1, {height}, {width}, {channels})",
        "Tensor range": tensor_range,
        "Dtype": "float32",
    }
    return resized, details
