"""Train a lightweight MobileNetV2 MRI classifier on CPU."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import tensorflow as tf

from common import CLASSES, PROJECT_ROOT, load_split, validate_split_images


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train MobileNetV2 using train.csv and val.csv only."
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=160)
    parser.add_argument("--out-dir", type=Path, default=Path("models"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    if hasattr(tf.config.experimental, "enable_op_determinism"):
        tf.config.experimental.enable_op_determinism()


def decode_image(path: tf.Tensor, img_size: int) -> tf.Tensor:
    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, (img_size, img_size))
    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
    return tf.ensure_shape(image, (img_size, img_size, 3))


def make_dataset(
    rows: list[dict],
    class_indices: dict[str, int],
    *,
    img_size: int,
    batch_size: int,
    training: bool,
    seed: int,
) -> tf.data.Dataset:
    paths = [str(row["image_path"]) for row in rows]
    labels = [class_indices[row["label"]] for row in rows]
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        dataset = dataset.shuffle(len(rows), seed=seed, reshuffle_each_iteration=True)
    dataset = dataset.map(
        lambda path, label: (decode_image(path, img_size), label),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    dataset = dataset.batch(batch_size)
    options = tf.data.Options()
    options.experimental_deterministic = True
    dataset = dataset.with_options(options)
    return dataset.prefetch(tf.data.AUTOTUNE)


def build_model(img_size: int, num_classes: int) -> tf.keras.Model:
    base = tf.keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False
    inputs = tf.keras.Input(shape=(img_size, img_size, 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def resolve_out_dir(out_dir: Path) -> Path:
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    return out_dir.resolve()


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.img_size < 32:
        raise ValueError("--epochs and --batch-size must be positive; --img-size >= 32")
    if args.img_size % 32 != 0:
        raise ValueError("--img-size must be divisible by 32 for MobileNetV2")

    seed_everything(args.seed)
    train_rows = load_split(PROJECT_ROOT / "splits" / "train.csv")
    val_rows = load_split(PROJECT_ROOT / "splits" / "val.csv")
    validate_split_images(train_rows)
    validate_split_images(val_rows)

    class_indices = {label: index for index, label in enumerate(CLASSES)}
    train_ds = make_dataset(
        train_rows,
        class_indices,
        img_size=args.img_size,
        batch_size=args.batch_size,
        training=True,
        seed=args.seed,
    )
    val_ds = make_dataset(
        val_rows,
        class_indices,
        img_size=args.img_size,
        batch_size=args.batch_size,
        training=False,
        seed=args.seed,
    )

    out_dir = resolve_out_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "best_model.keras"
    model = build_model(args.img_size, len(CLASSES))
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=2,
            restore_best_weights=True,
        ),
    ]
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=2,
    )

    best_epoch = int(np.argmin(history.history["val_loss"])) + 1
    history_payload = {
        "history": history.history,
        "best_epoch": best_epoch,
        "seed": args.seed,
        "config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "img_size": args.img_size,
            "train_rows": len(train_rows),
            "val_rows": len(val_rows),
            "model": "MobileNetV2 transfer learning",
        },
    }
    (out_dir / "training_history.json").write_text(
        json.dumps(history_payload, indent=2),
        encoding="utf-8",
    )
    (out_dir / "class_indices.json").write_text(
        json.dumps(class_indices, indent=2),
        encoding="utf-8",
    )
    print(f"Best model saved to: {checkpoint_path}")


if __name__ == "__main__":
    main()
