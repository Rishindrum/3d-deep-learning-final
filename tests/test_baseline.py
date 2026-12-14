"""Coarse evaluation is independent of PyTorch, optimizer output and labels."""

import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import evaluate_contact as ev
from contact_geometry import HAMER, read_json, save_json


class BaselineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = HAMER / "01_Pilot_index"
        cls.hand = read_json(cls.source / "baseline_hand.json")
        cls.board = read_json(cls.source / "fretboard.json")
        cls.camera = read_json(HAMER / "camera.json")

    def test_no_reference_or_refinement(self):
        image = ev.FRAMES / self.hand["sample_id"]
        with TemporaryDirectory() as tmp, patch.object(ev, "HAMER", Path(tmp)/"input"), \
                patch.object(ev, "EVALUATION", Path(tmp)/"output"), redirect_stdout(StringIO()):
            source = ev.HAMER / image.stem
            save_json(source/"baseline_hand.json", self.hand)
            pending = ev.evaluate_baseline(image, self.camera)
            self.assertIn("fretboard.json", pending["reason"])
            save_json(source/"fretboard.json", self.board)
            row = ev.evaluate_baseline(image, self.camera)
            self.assertEqual(len(row["fingertips"]), 5)
            self.assertIsNone(ev.baseline_summary([row])["accuracy"])
            viewer = (ev.EVALUATION/image.stem/"baseline.html").read_text()
            self.assertIn('"raw":null', viewer)
            self.assertNotIn("__REPORT_DATA__", viewer)
            self.assertNotIn("refined_hand.json", viewer)

    def test_synthetic_reference_and_separate_pixel_denominators(self):
        # Artificial label for testing the scoring path only.
        ref = dict(sample_id=self.hand["sample_id"], pixel_coordinates="original_distorted",
                   finger="index", string=2, fret=2, contact_status="verified", pixel_status="verified",
                   fingertip_pixel=self.hand["fingertips"]["index"]["hamer_target_pixel"])
        row = ev.baseline_metrics(self.hand, self.board, self.camera, ref)
        score = ev.baseline_summary([row])
        self.assertEqual(score["accuracy"], 1)
        self.assertEqual(score["median_raw_error_px"], 0)
        self.assertAlmostEqual(score["median_registered_error_px"], 9.367, places=3)
        self.assertIsNone(row["fingertips"]["thumb"]["exact_match"])
        ref.update(string=1, pixel_status="approximate")
        row = ev.baseline_metrics(self.hand, self.board, self.camera, ref)
        self.assertEqual(ev.baseline_summary([row])["accuracy"], 0)
        self.assertEqual(ev.baseline_summary([row])["pixel_n"], 0)
        ref["contact_status"] = "tentative"
        row = ev.baseline_metrics(self.hand, self.board, self.camera, ref)
        self.assertIsNone(row["fingertips"]["index"]["exact_match"])
        self.assertEqual(ev.baseline_summary([row])["contact_n"], 0)

    def test_raw_and_registered_mesh(self):
        metrics = ev.baseline_metrics(self.hand, self.board, self.camera)
        data = ev.viewer_data(self.source, ev.EVALUATION/self.source.name, self.hand,
                              self.board, self.camera, metrics, None)
        for tip in metrics["fingertips"].values():
            for projection, field in [("raw", "hamer_target_pixel"), ("registered", "projected_pixel")]:
                pixel = data[projection][tip["vertex_index"]]
                for a, b in zip(pixel, tip[field]):
                    self.assertAlmostEqual(a, b, places=3)


if __name__ == "__main__":
    unittest.main()
