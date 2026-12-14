"""Batch inference and ranked predictions for the butterfly classifier."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from lib.images import Photo, preprocess_image
from lib.species import SPECIES


def top_indices(scores: np.ndarray, count: int) -> np.ndarray:
    """Keep the table and per-image chart in the same rank order."""
    return np.argsort(scores)[::-1][:count]


def classify_images(
    model, images: Sequence[Photo], batch_size: int = 32, *, labels: Sequence[str] | None = None
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return a CSV-ready summary and the full score matrix in input order."""
    if not images:
        raise ValueError("Provide at least one photo.")
    if labels is not None and len(labels) != len(images):
        raise ValueError("Provide one label per photo.")
    inputs = np.stack([preprocess_image(content) for _, content in images])
    probabilities = np.asarray(model.predict(inputs, batch_size=batch_size, verbose=0))
    if probabilities.shape != (len(images), len(SPECIES)) or not np.isfinite(probabilities).all():
        raise ValueError("Expected a finite score for every photo and species.")
    rows = []
    for (filename, _), scores in zip(images, probabilities):
        first, second, third = top_indices(scores, 3)
        rows.append(
            {
                "filename": filename,
                "prediction": SPECIES[first],
                "confidence": float(scores[first]),
                "second_choice": SPECIES[second],
                "second_confidence": float(scores[second]),
                "third_choice": SPECIES[third],
                "third_confidence": float(scores[third]),
            }
        )
    results = pd.DataFrame(rows)
    if labels is not None:
        results.insert(1, "actual_species", list(labels))
        results["correct"] = results["actual_species"] == results["prediction"]
    return results, probabilities
