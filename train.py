"""
Train the plant disease detection model.

Usage:
    python train.py --epochs 15 --batch-size 32 --img-size 160 --architecture mobilenet
"""

import os
import json
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from model.build_model import build_model

TRAIN_DIR = "data/train"
VALID_DIR = "data/valid"
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "plant_disease_model.h5")
CLASS_INDEX_PATH = "class_indices.json"
HISTORY_PLOT_PATH = "training_history.png"


def parse_args():
    parser = argparse.ArgumentParser(description="Train plant disease detection model")
    parser.add_argument("--architecture", choices=["simple_cnn", "mobilenet"], default="mobilenet")
    parser.add_argument("--img-size", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--train-dir", default=TRAIN_DIR)
    parser.add_argument("--valid-dir", default=VALID_DIR)
    return parser.parse_args()


def build_data_generators(train_dir, valid_dir, img_size, batch_size):
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=25,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest",
    )
    valid_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=True,
    )
    valid_gen = valid_datagen.flow_from_directory(
        valid_dir,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )
    return train_gen, valid_gen


def plot_history(history, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(history.history["accuracy"], label="train")
    axes[0].plot(history.history["val_accuracy"], label="valid")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="train")
    axes[1].plot(history.history["val_loss"], label="valid")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(path)
    print(f"Saved training curves to {path}")


def main():
    args = parse_args()

    if not os.path.isdir(args.train_dir) or not os.listdir(args.train_dir):
        raise SystemExit(
            f"No training data found in '{args.train_dir}'.\n"
            f"Download a dataset (see README.md) and organize it as:\n"
            f"  {args.train_dir}/<ClassName>/*.jpg\n"
            f"  {args.valid_dir}/<ClassName>/*.jpg"
        )

    os.makedirs(MODEL_DIR, exist_ok=True)

    train_gen, valid_gen = build_data_generators(
        args.train_dir, args.valid_dir, args.img_size, args.batch_size
    )

    num_classes = len(train_gen.class_indices)
    print(f"Found {num_classes} classes.")

    # Save label map: index -> class name (used later at inference time)
    idx_to_class = {v: k for k, v in train_gen.class_indices.items()}
    with open(CLASS_INDEX_PATH, "w") as f:
        json.dump(idx_to_class, f, indent=2)
    print(f"Saved class index map to {CLASS_INDEX_PATH}")

    model = build_model(
        architecture=args.architecture,
        input_shape=(args.img_size, args.img_size, 3),
        num_classes=num_classes,
    )
    model.summary()

    callbacks = [
        ModelCheckpoint(MODEL_PATH, save_best_only=True, monitor="val_accuracy", mode="max"),
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
    ]

    history = model.fit(
        train_gen,
        validation_data=valid_gen,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    model.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

    plot_history(history, HISTORY_PLOT_PATH)


if __name__ == "__main__":
    main()
