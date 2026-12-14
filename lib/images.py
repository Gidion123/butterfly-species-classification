"""Read labeled samples and prepare photo bytes for the CNN."""

import io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

Photo = tuple[str, bytes]


def available_samples(catalog_path: Path, directory: Path) -> pd.DataFrame:
    """A checkout contains only a subset of the original training catalog."""
    if not catalog_path.is_file() or not directory.is_dir():
        return pd.DataFrame(columns=["filename", "label"])
    catalog = pd.read_csv(catalog_path, usecols=["filename", "label"])
    available = {p.name for p in directory.glob("*.jpg") if p.is_file()}
    return catalog[catalog["filename"].isin(available)]


def read_samples(sample: pd.DataFrame, directory: Path) -> tuple[list[Photo], list[str]]:
    images = [(name, (directory / name).read_bytes()) for name in sample["filename"]]
    return images, sample["label"].tolist()


def preprocess_image(data: bytes) -> np.ndarray:
    """Match the training generator's RGB conversion, interpolation and scaling."""
    with Image.open(io.BytesIO(data)) as image:
        resized = image.convert("RGB").resize((128, 128), Image.Resampling.NEAREST)
        return np.asarray(resized, dtype="float32") / 255.0
