"""Exercise the interactive sample gallery and research controls."""

from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from lib import paths


class DashboardTests(TestCase):
    def test_gallery_survives_research_controls(self):
        app = AppTest.from_file(str(paths.ROOT / "app.py"), default_timeout=90).run()
        self.assertFalse(app.exception)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.selectbox[0].options), 8)
        photos, results, scores = app.session_state["classification_results"]
        self.assertEqual(scores.shape, (8, 75))
        self.assertEqual(results.filename.tolist(), [p[0] for p in photos])
        self.assertEqual(results["correct"].dtype, bool)
        tags = app.dataframe[0].value["correct"]
        for tag, correct in zip(tags, results["correct"], strict=True):
            self.assertEqual(list(tag), ["✓ Correct" if correct else "✕ Incorrect"])
        app.selectbox[0].select_index(3).run()
        app.radio[0].set_value("Training vs validation").run()
        app.radio[1].set_value("Lowest 10").run()
        self.assertFalse(app.exception)
        self.assertTrue(app.session_state["classification_results"][1].equals(results))

    def test_research_is_available_without_checkpoint(self):
        with patch.object(paths, "BUTTERFLY_MODEL", paths.ROOT / "missing.keras"):
            app = AppTest.from_file(str(paths.ROOT / "app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertTrue(app.warning)
        self.assertEqual(len(app.tabs), 3)
        self.assertTrue(app.get("plotly_chart"))

    def test_bad_upload_displays_a_readable_error(self):
        photo = BytesIO(b"not a photo")
        photo.name = "broken.jpg"
        with patch("streamlit.file_uploader", return_value=[photo]):
            app = AppTest.from_file(str(paths.ROOT / "app.py"), default_timeout=90).run()
        self.assertFalse(app.exception)
        self.assertIn("could not be read", app.error[0].value)
        self.assertNotIn("classification_results", app.session_state)
