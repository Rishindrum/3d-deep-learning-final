import unittest

import numpy as np

from handcontact.typing_pose import (
    RAY,
    PoseInput,
    corrupt,
    project_to_image_plane,
    refine,
    shared_update,
)


class TypingPoseTest(unittest.TestCase):
    def test_correction_preserves_view_and_missing_observations(self):
        positions = np.zeros((25, 10, 3))
        positions[:, 3] += 8 * RAY
        visible = np.ones((25, 10), bool)
        visible[:, 6] = False
        pose = PoseInput(positions, visible)
        rows = np.array([[200, 0, 3]])
        xyz = refine(
            pose,
            rows,
            np.zeros((1, 3)),
            np.zeros(10),
            19,
            gated=True,
            event_spread=2.4,
            zero_prior=True,
        )
        np.testing.assert_allclose(project_to_image_plane(xyz - positions), 0, atol=1e-12)
        np.testing.assert_array_equal(xyz[:, 6], positions[:, 6])
        self.assertLess(np.linalg.norm(xyz[12, 3]), 8)
        self.assertGreater(xyz[12, 3] @ RAY, 0)

    def test_perspective_rays_preserve_angular_projection(self):
        xyz = np.zeros((25, 10, 3))
        xyz[..., 0] = np.arange(10) * 3
        xyz[..., 2] = 8
        camera = np.array([11.0, -18.0, 60.0])
        rays = xyz - camera
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        pose = PoseInput(xyz, np.ones((25, 10), bool))
        corrected = refine(
            pose,
            np.array([[200, 0, 3]]),
            np.zeros((1, 3)),
            np.zeros(10),
            19,
            gated=True,
            rays=rays,
        )
        np.testing.assert_allclose(np.cross(corrected - camera, rays), 0, atol=1e-12)
        self.assertLess(corrected[12, 3, 2], xyz[12, 3, 2])

    def test_weak_evidence_shrinks_toward_original_pose(self):
        values, confidence = shared_update(np.ones(3), np.array([0, 2, 12]), 2.4, zero_prior=True)
        self.assertEqual(values[0], 0)
        self.assertLess(confidence[1], 0.25)
        self.assertGreater(confidence[2], 0.9)
        frame = PoseInput(np.zeros((32, 10, 3)), np.ones((32, 10), bool))
        refined = refine(
            frame,
            np.empty((0, 3)),
            np.zeros((1, 3)),
            np.zeros(10),
            19,
            gated=True,
            event_spread=2.4,
            zero_prior=True,
        )
        np.testing.assert_array_equal(refined, frame.xyz)

    def test_event_weight_alignment_after_filtering(self):
        positions = np.zeros((61, 10, 3))
        positions[:, 3] += 8 * RAY
        visible = np.ones((61, 10), bool)
        visible[15, 3] = False
        frame = PoseInput(positions, visible)
        cues = np.array([[-100, 0, 3], [250, 0, 3], [500, 0, 3], [550, 0, 4]])
        options = dict(gated=True, event_spread=2.4, zero_prior=True, shared_sigma=12)
        inputs = (np.zeros((1, 3)), np.zeros(10), 19)
        expected = refine(frame, cues[2:3], *inputs, **options)
        actual = refine(frame, cues, *inputs, event_weights=[0.5, 0.5, 1.0, 0.0], **options)
        np.testing.assert_allclose(expected, actual)
        np.testing.assert_allclose(project_to_image_plane(actual - positions), 0, atol=1e-12)
        self.assertGreater(np.linalg.norm(actual[10] - positions[10]), 0)

    def test_independent_drift_keeps_left_hand_and_image_noise_paired(self):
        frame = PoseInput(np.zeros((128, 10, 3)), np.ones((128, 10), bool))
        shared = corrupt(frame, 6, 200)
        separate = corrupt(frame, 6, 200, independent_hands=True)
        delta = separate.xyz - shared.xyz
        np.testing.assert_array_equal(delta[:, :5], 0)
        np.testing.assert_allclose(project_to_image_plane(delta), 0, atol=1e-12)
        np.testing.assert_allclose(delta[:, 5], delta[:, 9], atol=1e-12)
        self.assertGreater(np.linalg.norm(delta[:, 5]), 0)

    def test_corruption_changes_only_view_depth_between_noise_levels(self):
        frame = PoseInput(np.zeros((100, 10, 3)), np.ones((100, 10), bool))
        a, b = (corrupt(frame, depth, 200) for depth in (0, 12))
        np.testing.assert_allclose(project_to_image_plane(a.xyz - b.xyz), 0, atol=1e-12)
        self.assertGreater(np.abs((a.xyz - b.xyz) @ RAY).max(), 0)


if __name__ == "__main__":
    unittest.main()
