"""Check how the gallery distinguishes reference labels from model confidence."""

from unittest import TestCase

import pandas as pd

from ui.results import prediction_caption


class CaptionTests(TestCase):
    def test_low_confidence_match_is_correct(self):
        caption = prediction_caption(
            pd.Series(
                {
                    "prediction": "MONARCH",
                    "actual_species": "MONARCH",
                    "confidence": 0.29,
                    "correct": True,
                }
            )
        )
        self.assertIn("is-correct", caption)
        self.assertIn("✓ Correct", caption)
        self.assertIn("29% confidence", caption)
        self.assertNotIn("Actual species", caption)

    def test_high_confidence_mismatch_shows_reference(self):
        caption = prediction_caption(
            pd.Series(
                {
                    "prediction": "LARGE MARBLE",
                    "actual_species": "EASTERN DAPPLE WHITE",
                    "confidence": 0.98,
                    "correct": False,
                }
            )
        )
        self.assertIn("is-incorrect", caption)
        self.assertIn("✕ Incorrect", caption)
        self.assertIn("Large Marble", caption)
        self.assertIn("Eastern Dapple White", caption)
        self.assertIn("98% confidence", caption)

    def test_unlabeled_photo_is_neutral(self):
        caption = prediction_caption(pd.Series({"prediction": "VICEROY", "confidence": 0.96}))
        self.assertNotIn("verdict", caption)
        self.assertNotIn("Actual species", caption)
        self.assertIn("Viceroy", caption)
        self.assertIn("96% confidence", caption)
