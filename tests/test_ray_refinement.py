"""Regression checks for depth-only transport and ambiguous guitar pitch."""

import unittest

import numpy as np
from scipy.optimize import minimize_scalar

from handcontact.adapters import REAL, guitar
from handcontact.geometry import InteractionObject, layout
from handcontact.guitar_scale import refine_note
from handcontact.ray_refinement import (
    CONTACT_SD_MM,
    DEPTH_SD_MM,
    FREE,
    MAX_SHIFT_MM,
    Hypotheses,
    closest_along_rays,
    describe,
    depth_decision,
    leading_contact,
    update,
)
from scripts.run_guitar_transfer import OPEN_STRING_MIDI, training_scene


class RayRefinementTests(unittest.TestCase):
    def test_bounded_solver_on_segment_and_rectangle(self):
        obj = InteractionObject(
            centers=np.array([[15, 0, 90], [5, 2, 150]]),
            axes=np.repeat(np.eye(3)[None], 2, axis=0),
            half=np.array([[2, 0], [3, 1]]),
            labels=[0, 1],
        )
        points = np.array([[8.0, 1.0, 100.0], [2.0, -3.0, 140.0]])
        shifts, gaps = closest_along_rays(points, obj.centers, obj.axes, obj.half)
        for i, point in enumerate(points):
            ray = point / np.linalg.norm(point)
            for j in range(len(obj.labels)):

                def objective(step):
                    gap = obj.distances((point + step * ray)[None])[0, j]
                    return gap**2 + (step * CONTACT_SD_MM / DEPTH_SD_MM) ** 2

                ref = minimize_scalar(
                    objective, bounds=(-MAX_SHIFT_MM, MAX_SHIFT_MM), method="bounded"
                )
                self.assertAlmostEqual(shifts[i, j], ref.x, delta=1e-4)
                self.assertAlmostEqual(
                    gaps[i, j], obj.distances((point + shifts[i, j] * ray)[None])[0, j]
                )

    def test_full_mesh_projection_and_abstention(self):
        obs = guitar(REAL[1])
        hypotheses = describe(obs)
        finger = obs.hand.names.index("index")
        region = obs.obj.labels.index((1, 1))
        points = update(obs, hypotheses, (finger, region), 0.8, 0.5)
        self.assertGreater(np.linalg.norm(points - obs.hand.vertices), 1.0)
        self.assertTrue((points[:, 2] > 0).all())
        np.testing.assert_allclose(
            obs.camera.project(points),
            obs.camera.project(obs.hand.vertices),
            atol=1e-8,
            rtol=0,
        )
        np.testing.assert_array_equal(update(obs, hypotheses, FREE), obs.hand.vertices)

    def test_uniform_refinement_preserves_projection_and_mesh_proportions(self):
        obs = guitar(REAL[1])
        fit = refine_note(obs)
        self.assertNotEqual(fit.pair, FREE)
        before = obs.hand.vertices
        self.assertGreater(np.linalg.norm(fit.vertices - before), 1.0)
        np.testing.assert_allclose(
            obs.camera.project(fit.vertices),
            obs.camera.project(before),
            atol=1e-8,
            rtol=0,
        )
        edges = obs.hand.faces[:, :2]
        before_lengths = np.linalg.norm(
            before[edges[:, 0]] - before[edges[:, 1]], axis=1
        )
        after_lengths = np.linalg.norm(
            fit.vertices[edges[:, 0]] - fit.vertices[edges[:, 1]], axis=1
        )
        np.testing.assert_allclose(
            after_lengths, before_lengths * fit.scale, atol=1e-10
        )
        i, j = fit.pair
        old = obs.obj.distances(obs.hand.points)[i, j]
        new = obs.obj.distances(fit.vertices[obs.hand.tips])[i, j]
        self.assertLess(new, old)
        obs.visible[:] = False
        abstain = refine_note(obs)
        self.assertEqual(abstain.pair, FREE)
        np.testing.assert_array_equal(abstain.vertices, before)

    def test_shared_pitch_and_no_candidate(self):
        board = layout("guitar", np.zeros(3), np.eye(3))
        string, fret = np.asarray(board.labels).T
        pitches = OPEN_STRING_MIDI[string - 1] + fret
        a = board.labels.index((1, 1))
        b = board.labels.index((2, 6))
        self.assertEqual(pitches[a], pitches[b])
        scores = np.zeros(len(board.labels) + 1)
        scores[a], scores[b] = 1.0, 2.0
        hypotheses = Hypotheses(scores[:, None], np.zeros((1, len(board.labels))))
        allowed = pitches == pitches[a]
        pair, with_hover = leading_contact(hypotheses, np.ones(1), regions=allowed)
        self.assertEqual(pair, (0, b))
        _, given_press = leading_contact(
            hypotheses, np.ones(1), regions=allowed, known_active=True
        )
        self.assertGreater(given_press, with_hover)
        self.assertEqual(
            leading_contact(
                hypotheses, np.ones(1), regions=pitches == -1, known_active=True
            ),
            (FREE, 0.0),
        )

    def test_training_and_calibration_both_include_hovers(self):
        # The generator uses every fifth scene for development.
        strata = {True: [], False: []}
        for scene in range(0, 500, 5):
            strata[training_scene(f"keyboard-{scene:04d}")].append(scene // 5)
        for indices in strata.values():
            self.assertEqual(len(indices), 50)
            self.assertIn(sum(i % 4 == 3 for i in indices), (12, 13))
            self.assertEqual({i % 5 for i in indices if i % 4 == 3}, set(range(5)))

    def test_agreement_changes_gain_at_equal_contact_confidence(self):
        scores = np.array([[3.0], [3.0], [0.0]])
        agree = depth_decision(Hypotheses(scores, np.array([[10.0, 10.0]])), np.ones(1))
        conflict = depth_decision(
            Hypotheses(scores, np.array([[10.0, -10.0]])), np.ones(1)
        )
        self.assertEqual(agree.probability, conflict.probability)
        self.assertGreater(agree.gain_mm, 8)
        self.assertLess(conflict.gain_mm, 0)
        free = depth_decision(Hypotheses(-scores, np.array([[10.0, 10.0]])), np.ones(1))
        self.assertLess(free.gain_mm, 0)
