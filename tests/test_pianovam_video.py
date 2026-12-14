import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path

import cv2
import numpy as np

from handcontact.pianovam_attribution import frame_features, hand_mask
from handcontact.pianovam_data import BLACK, Clip, FPS
from handcontact.pianovam_fusion import (
    EDGE,
    MODES,
    RIGHT,
    candidates_audit,
    combine,
    evaluate,
    metrics,
    operating_point,
    visual_input,
)
from handcontact.pianovam_video import check_times, grid, measure


class KeyVideoTest(unittest.TestCase):
    def test_pts_rejects_missing_extra_or_duplicate_frames(self):
        log = "n: 0 pts: 15 pts_time:0.25\nn: 1 pts: 16 pts_time:0.266667"
        self.assertLess(check_times(log, 15, 2), 0.001)
        for start, count in [(14, 2), (15, 3)]:
            with self.assertRaises(ValueError):
                check_times(log, start, count)
        with self.assertRaises(ValueError):
            check_times(log.replace("0.266667", "0.25"), 15, 2)

    def test_front_edge_in_synthetic_pixels(self):
        record = dict(
            Point_LT="100, 350", Point_RT="1820, 350", Point_RB="1820, 550", Point_LB="100, 550"
        )
        top, source = grid(record)
        image = np.zeros((320, 960, 3), np.uint8)
        image[: 550 - top] = 240
        measurement = measure(image, source)
        self.assertTrue((measurement[~BLACK, 0] >= EDGE).all())
        self.assertTrue((measurement[BLACK, 0] == 0).all())
        self.assertTrue((measurement[~BLACK, 1] > 0).all())

    def test_masked_features_do_not_read_excluded_pixels(self):
        record = dict(
            Point_LT="100, 350", Point_RT="1820, 350", Point_RB="1820, 550", Point_LB="100, 550"
        )
        top, source = grid(record)
        points = np.full((1, 2, 21, 2), np.nan, np.float32)
        points[0, 0, :4] = [[0.3, 0.45], [0.5, 0.45], [0.3, 0.52], [0.5, 0.52]]
        mask = hand_mask(points[0], top).astype(bool)
        # Exclude the interpolation boundary between the mask and its surroundings.
        interior = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        clean = np.zeros((320, 960, 3), np.uint8)
        edited = clean.copy()
        edited[interior] = 220
        a = frame_features(points, clean, source, top, 0)
        b = frame_features(points, edited, source, top, 0)
        np.testing.assert_array_equal(a[:, :9], b[:, :9])
        np.testing.assert_array_equal(a[:, 18:], b[:, 18:])
        self.assertTrue(np.any(a[:, 9:18] != b[:, 9:18]))

    def test_window_and_controls(self):
        data = np.zeros((14, 88, 9), np.uint8)
        data[:, 0, 0] = np.arange(14)
        seq, static = visual_input(data, np.array([1]), np.array([0]))
        np.testing.assert_allclose(seq[0, :, 0] * 255, np.arange(1, 14, 2))
        self.assertEqual(static.shape, (1, 1))
        self.assertTrue((RIGHT != np.arange(88)).all())
        np.testing.assert_array_equal(BLACK, BLACK[RIGHT])
        base = np.zeros((FPS, 88))
        logits = np.full_like(base, -np.log(3))
        logits[0, RIGHT[0]] = 9
        scores = combine(base, logits, base.astype(bool))
        self.assertEqual(scores["neighbor"][0, 0], 2)
        self.assertEqual(scores["fusion"][0, 0], 0)
        self.assertEqual(scores["visible"].max(), 0)
        self.assertEqual(scores["lag"][FPS // 2, RIGHT[0]], 2)
        self.assertEqual(scores["lag"][: FPS // 2].max(), 0)

    def test_coverage_ties_and_unattainable_recall(self):
        tracks = np.full((72, 10, 6), np.nan)
        tracks[:, 1, :] = 0
        clip = Clip(
            tracks, 100, np.array([[105, 0], [115, 87]]), np.array([[105, 0, 1], [115, 87, 2]])
        )
        data = np.zeros((72, 88, 9), np.uint8)
        audit = candidates_audit(clip, data)
        self.assertEqual(audit["candidate_misses"], 1)
        self.assertEqual(audit["pair_misses"], 1)
        rows = {
            "a": dict(
                midi=clip.midi.tolist(),
                peaks=[(0.9, 105, 0, 1), (0.9, 106, 0, 1), (0.2, 135, 30, 5)],
            )
        }
        point = operating_point(rows)
        self.assertEqual(point, dict(threshold=0.9, reachable=True))
        report = metrics(rows, {"a": clip}, {"a": data}, point)
        self.assertAlmostEqual(report["matched_fp_min"], 48)
        self.assertEqual(report["fp_min"], 60)
        self.assertEqual(report["joint_recall"], 0.5)
        rows["a"]["peaks"] = rows["a"]["peaks"][2:]
        point = operating_point(rows)
        self.assertFalse(point["reachable"])
        self.assertIsNone(metrics(rows, {"a": clip}, {"a": data}, point)["matched_fp_min"])

    def test_nested_performer_isolation(self):
        groups = [["a", "b"], ["c"], ["d"]]

        class Fake:
            midi = np.array([[0, 0]])

        videos = {n: Fake() for n in "abcd"}

        def fake_training(train, *args):
            return set(train)

        def fake_infer(v, name, hand, vision):
            self.assertFalse(name in hand or name in vision)
            self.assertEqual(hand, vision)
            self.assertEqual("a" in hand, "b" in hand)
            return {mode: [(1.0, 0, 0, 0)] for mode in MODES}

        with (
            TemporaryDirectory() as root,
            patch.multiple(
                "handcontact.pianovam_fusion",
                training_data=fake_training,
                key_training=fake_training,
                learn=lambda x, _: x,
                infer=fake_infer,
                metrics=lambda *args: dict(ap=1.0),
            ),
        ):
            folds = evaluate(videos, {n: n for n in videos}, groups, Path(root))
        self.assertEqual(folds[0]["train"], ["c", "d"])
