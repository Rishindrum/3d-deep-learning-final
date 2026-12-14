"""Controlled assertions, with no writes to the tracked exchange."""

import unittest

import numpy as np

from handcontact.adapters import ROOT, guitar, REAL
from handcontact.baselines import nearest, original
from handcontact.evaluation import aggregate, paired
from handcontact.geometry import layout
from handcontact.io import encode, read
from handcontact.optimization import candidates, fit, project, select, tensor
from handcontact.synthetic import generate, ground_truth, observe


class GeneralizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = dict(read(ROOT / "configs/milestone_1.yaml"), per_family=40)
        cls.cases = list(generate(cls.config))

    def test_geometry(self):
        keys = layout("keyboard", np.zeros(3), np.eye(3))
        c = keys.centers[0]
        sample = np.array([c + [0, 0, 3], c - [0, 0, 4], c + [10, 0, 0]])
        np.testing.assert_allclose(keys.closest(sample)[:, 0], [c, c, c + [9, 0, 0]])
        np.testing.assert_allclose(keys.signed_distance(sample)[:2], [3, -4])
        segments = layout("guitar", np.zeros(3), np.eye(3))
        self.assertEqual(segments.distances(segments.centers).shape, (72, 72))
        np.testing.assert_allclose(segments.signed_distance(segments.centers), 2)
        buttons = layout("buttons", np.zeros(3), np.eye(3))
        self.assertAlmostEqual(buttons.signed_distance([buttons.centers[0] + [9, 0, 0]])[0], 3)

    def test_projection_and_distortion(self):
        obs = guitar(REAL[0])
        pts = obs.hand.vertices
        np.testing.assert_allclose(
            project(tensor(pts), obs.camera).numpy(), obs.camera.project(pts), atol=1e-8
        )
        self.assertIsNone(obs.obj.signed_distance(pts))

    def test_deterministic_stratification_and_scene_geometry(self):
        self.assertEqual(encode(self.cases), encode(list(generate(self.config))))
        groups = {"dev": set(), "test": set()}
        for row, truth in self.cases:
            self.assertFalse({"finger", "region", "noise", "split"} & row.keys())
            groups[truth["split"]].add(truth["group"])
            clean, obj = ground_truth(row, truth)
            self.assertGreaterEqual(obj.signed_distance(clean).min(), -1e-6)
            if truth["finger"] >= 0:
                tip = clean[observe(row).hand.tips[truth["finger"]]]
                self.assertLess(obj.distances(tip[None])[0, truth["region"]], 1e-6)
        self.assertFalse(groups["dev"] & groups["test"])
        self.assertEqual(len(groups["dev"]), 12)
        self.assertEqual(sum(t["finger"] < 0 for _, t in self.cases), 30)

    def test_exact_recovery_and_hover(self):
        for family in self.config["families"]:
            for active in (True, False):
                row, t = next(
                    (r, t)
                    for r, t in self.cases
                    if r["family"] == family and (t["finger"] >= 0) == active and t["finger"] != 0
                )
                obs = observe(row)
                clean, obj = ground_truth(row, t)
                obs.hand.vertices = clean
                obs.obj = obj
                obs.pixels = obs.camera.project(obs.hand.points)
                obs.visible[:] = True
                fitted = fit(obs)
                pred = select(obs, fitted, 1e-6, 1.0)
                self.assertEqual(pred.event.key, (t["finger"], t["region"]))
                np.testing.assert_allclose(clean, pred.vertices, atol=1e-6)
                self.assertTrue(0 <= pred.diagnostics["confidence"] <= 1)

    def test_reference_isolation_and_repeatability(self):
        row, t = self.cases[0]
        a = observe(row)
        before = fit(a)
        # A contradictory reference cannot affect candidate generation or inference.
        wrong = dict(t, finger=3, region=5)
        ground_truth(row, wrong)
        after = fit(observe(row))
        for x, y in zip(before, after):
            np.testing.assert_allclose(x, y, rtol=0, atol=1e-9)
        a.visible[:] = False
        self.assertFalse(nearest(a, "B1").event.active)
        self.assertIn((-1, -1), candidates(a))
        self.assertTrue(any(i == 0 for i, j in candidates(a)))

    def test_b4_adapter(self):
        import cv2

        obs = guitar(REAL[0])
        image = cv2.imread(str(ROOT / "data/guitar/frames" / (REAL[0] + ".png")), 0)
        p = original(obs, image)
        i, j = p.event.key
        self.assertEqual(obs.hand.names[i], "index")
        self.assertEqual(obs.obj.labels[j], (2, 2))
        gap = obs.obj.distances(p.vertices[obs.hand.tips])[i, j]
        self.assertAlmostEqual(gap, 0.13742, delta=0.01)

    def test_failures_and_paired_groups(self):
        good = dict(
            id="a", group="x", active=True, detected=True, correct=True, tip_mm=1, hand_mm=2
        )
        bad = dict(id="b", group="x", active=True, error="failed fit")
        self.assertEqual(aggregate([good, bad])["accuracy"], 0.5)
        report = paired([good, bad], [good, dict(good, id="b")], dict(self.config, bootstrap=10))
        self.assertEqual(report["accuracy"]["groups"], 1)
        self.assertEqual(report["accuracy"]["delta"], 0.5)
        self.assertEqual(report["tip_mm"]["n"], 1)
