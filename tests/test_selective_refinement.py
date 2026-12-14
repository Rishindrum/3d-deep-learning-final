import unittest
from pathlib import Path

import numpy as np

from handcontact.io import read
from handcontact.optimization import Settings, fit, select
from handcontact.synthetic import generate, observe
from selective_refinement.calibration import best_point, grouped_folds, tradeoff
from selective_refinement.decision import evidence, predict, train_gate


class SelectiveRefinementTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = dict(read(Path("configs/milestone_1.yaml")), per_family=40)
        cls.rows = [row for row, _ in list(generate(config))[:2]]
        cls.obs = observe(cls.rows[0])
        cls.fitted = fit(cls.obs, Settings(steps=5))
        cls.gate = train_gate(np.zeros((4, 7)), np.array([0, 1, 0, 1]), 1)

    def test_free_and_active_preserve_shared_fit_and_vertices(self):
        obs, fitted = self.obs, self.fitted
        before = obs.hand.vertices.copy()
        free = predict(obs, fitted, self.gate, 0, 0.5, external_activation=0)
        forced = predict(obs, fitted, self.gate, 0, 0.5, external_activation=1)
        shared = select(obs, fitted, 0, 1, variant="forced")
        self.assertEqual(free.event.key, (-1, -1))
        self.assertEqual(forced.event.key, shared.event.key)
        np.testing.assert_array_equal(forced.vertices, shared.vertices)
        np.testing.assert_array_equal(obs.hand.vertices, before)
        self.assertEqual(free.vertices.shape, before.shape)
        self.assertEqual(forced.diagnostics["activation_probability"], 1)
        for bad in (-0.1, np.nan, 1.1):
            with self.assertRaises(ValueError):
                predict(obs, fitted, self.gate, 0, 0.5, external_activation=bad)

    def test_features_and_predictions_ignore_names_labels_and_order(self):
        public = [dict(row, id=f"renamed-{i}", split="new", label=-1) for i, row in enumerate(self.rows)]
        fits = [self.fitted, fit(observe(self.rows[1]), Settings(steps=5))]
        reference = {}
        for row, fitted in zip(self.rows, fits):
            obs = observe(row)
            info = evidence(obs, fitted)
            reference[row["id"]] = (info.features(info.rank(1)), predict(obs, fitted, self.gate, 1, .5))
        for row, renamed, fitted in reversed(list(zip(self.rows, public, fits))):
            obs = observe(renamed)
            info = evidence(obs, fitted)
            truth_features, truth_pred = reference[row["id"]]
            np.testing.assert_array_equal(info.features(info.rank(1)), truth_features)
            predicted = predict(obs, fitted, self.gate, 1, .5)
            self.assertEqual(predicted.event.key, truth_pred.event.key)
            np.testing.assert_array_equal(predicted.vertices, truth_pred.vertices)

    def test_group_split_and_threshold_respect_ties_and_failed_fits(self):
        groups = np.repeat([str(i) for i in range(20)], 2)
        strata = [("guitar", i < 20) for i in range(40)]
        folds = grouped_folds(groups, strata, 5, 7)
        np.testing.assert_array_equal(folds[::2], folds[1::2])
        self.assertEqual(set(folds), set(range(5)))
        scores = np.array([.9, .7, .7, .1, -np.inf, .6])
        active = np.array([1, 0, 1, 0, 1, 1], bool)
        curve = tradeoff(scores, active, active)
        self.assertAlmostEqual(best_point(curve, .50)["accuracy"], .75)
        self.assertAlmostEqual(best_point(curve, .49)["accuracy"], .25)
        self.assertEqual(best_point(curve, .50)["hover_fp"], .5)
