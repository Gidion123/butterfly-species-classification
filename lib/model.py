"""Restore the trained CNN, including the weight-only compatibility path."""

import tempfile
import zipfile
from pathlib import Path

from lib.species import SPECIES


def _build_network():
    """Match the layer order of the K3 checkpoint for weight-only loading."""
    from keras import Sequential, layers

    return Sequential(
        [
            layers.Input(shape=(128, 128, 3)),
            layers.Conv2D(32, (3, 3), padding="same"),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), padding="same"),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(128, (3, 3), padding="same"),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(256, (3, 3), padding="same"),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),
            layers.GlobalAveragePooling2D(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.6),
            layers.Dense(len(SPECIES), activation="softmax"),
        ],
        name="cnn_lr_scheduling",
    )


def load_model(path):
    from keras.models import load_model as load_keras_model

    try:
        return load_keras_model(path, compile=False)
    except (TypeError, ValueError):
        # Keras 3 may reject the input shape stored in a Keras 2.15 layer config.
        with tempfile.TemporaryDirectory() as directory:
            with zipfile.ZipFile(path) as archive:
                archive.extract("model.weights.h5", directory)
            model = _build_network()
            model.load_weights(str(Path(directory) / "model.weights.h5"))
        return model
