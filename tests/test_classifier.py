"""Verify image preparation, label ordering and the bundled checkpoint."""

from io import BytesIO
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

from lib import paths
from lib.butterfly import classify_images, top_indices
from lib.images import available_samples, preprocess_image, read_samples
from lib.model import load_model
from lib.species import SPECIES


class ImageTests(TestCase):
    def test_grayscale_is_resized_and_scaled(self):
        buffer = BytesIO()
        Image.new("L", (3, 5), 127).save(buffer, format="PNG")
        image = preprocess_image(buffer.getvalue())
        self.assertEqual(image.shape, (128, 128, 3))
        self.assertEqual(image.dtype, np.float32)
        np.testing.assert_allclose(image, 127 / 255)

    def test_catalog_matches_model_and_samples_are_local(self):
        catalog = pd.read_csv(paths.BUTTERFLY_TRAIN_CSV)
        self.assertEqual(sorted(catalog.label.unique()), list(SPECIES))
        available = available_samples(paths.BUTTERFLY_TRAIN_CSV, paths.BUTTERFLY_TRAIN_DIR)
        self.assertGreaterEqual(len(available), 8)
        photos, labels = read_samples(available.head(8), paths.BUTTERFLY_TRAIN_DIR)
        self.assertEqual([name for name, _ in photos], available.filename.head(8).tolist())
        self.assertEqual(labels, available.label.head(8).tolist())

    def test_invalid_batches_do_not_run_inference(self):
        model = Mock()
        with self.assertRaises(UnidentifiedImageError):
            classify_images(model, [("broken.jpg", b"invalid")])
        with self.assertRaises(ValueError):
            classify_images(model, [])
        with self.assertRaises(ValueError):
            classify_images(model, [("missing.jpg", b"")], labels=[])
        model.predict.assert_not_called()


class ClassifierTests(TestCase):
    def setUp(self):
        self.photo = ("Image_1.jpg", (paths.BUTTERFLY_TRAIN_DIR / "Image_1.jpg").read_bytes())

    def test_checkpoint_and_top_matches(self):
        model = load_model(paths.BUTTERFLY_MODEL)
        results, scores = classify_images(model, [self.photo])
        self.assertEqual(scores.shape, (1, 75))
        np.testing.assert_allclose(scores.sum(axis=1), 1, atol=1e-5)
        self.assertEqual(results.prediction[0], "SOUTHERN DOGFACE")
        self.assertNotIn("correct", results)
        self.assertEqual(
            [SPECIES[i] for i in top_indices(scores[0], 5)[:3]],
            results.loc[0, ["prediction", "second_choice", "third_choice"]].tolist(),
        )

    def test_duplicate_names_keep_independent_predictions(self):
        model = Mock()
        model.predict.return_value = np.eye(len(SPECIES))[:2]
        results, _ = classify_images(model, [self.photo, self.photo], labels=[SPECIES[0]] * 2)
        self.assertEqual(results.prediction.tolist(), list(SPECIES[:2]))
        self.assertEqual(results.correct.tolist(), [True, False])

    def test_incomplete_and_nonfinite_scores_are_rejected(self):
        model = Mock()
        for bad in [np.zeros((1, 74)), np.empty((0, 75)), np.full((1, 75), np.nan)]:
            model.predict.return_value = bad
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                classify_images(model, [self.photo])
