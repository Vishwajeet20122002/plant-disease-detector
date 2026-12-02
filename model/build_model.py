"""
Model architectures for the Plant Disease Detection System.

Two options are provided:
  1. simple_cnn   - a from-scratch CNN (good for learning / small datasets)
  2. mobilenet    - MobileNetV2 transfer learning (recommended, higher accuracy)
"""

from tensorflow.keras import layers, models, Input
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam


def build_simple_cnn(input_shape=(160, 160, 3), num_classes=38):
    """A compact 4-block CNN trained entirely from scratch."""
    model = models.Sequential([
        Input(shape=input_shape),

        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(256, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),

        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_mobilenet(input_shape=(160, 160, 3), num_classes=38, fine_tune_at=None):
    """
    MobileNetV2 backbone pretrained on ImageNet + custom classification head.
    This is the recommended architecture: faster to train and much more
    accurate than a from-scratch CNN, especially with limited data.

    fine_tune_at: if set (e.g. 100), unfreezes layers from that index onward
                  for fine-tuning after initial head-only training.
    """
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = fine_tune_at is not None

    if fine_tune_at is not None:
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False

    inputs = Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=Adam(learning_rate=1e-4 if fine_tune_at else 1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_model(architecture="mobilenet", input_shape=(160, 160, 3), num_classes=38):
    if architecture == "simple_cnn":
        return build_simple_cnn(input_shape, num_classes)
    elif architecture == "mobilenet":
        return build_mobilenet(input_shape, num_classes)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")
