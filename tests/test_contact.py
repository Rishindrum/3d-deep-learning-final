"""Run from repo root with python -m unittest discover -s tests."""

import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from contact_geometry import HAMER, check_frame, plane, read_contact, read_json, segments
from evaluate_contact import compare, pixels, summarize
from refine_contact import controlled, project, refine, solve, tensor, write_comparison


class ContactTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = HAMER / "01_Pilot_index"
        cls.camera = read_json(HAMER / "camera.json")
        cls.hand = read_json(folder / "baseline_hand.json")
        cls.board = read_json(folder / "fretboard.json")

    def test_projection_matches_opencv(self):
        xyz = self.hand["vertices_mm"]
        np.testing.assert_allclose(project(tensor(xyz), self.camera).numpy(),
                                   pixels(xyz, self.camera), rtol=0, atol=1e-8)

    def test_controlled(self):
        cases = controlled(self.camera)["cases"]
        self.assertEqual(cases["hover"]["before"]["contact_mm"], 10)
        self.assertEqual(cases["hover"]["before"]["collision_mm"], 0)
        self.assertEqual(cases["penetration"]["before"]["collision_mm"], 8)
        for run in cases.values():
            self.assertLess(run["final_error_to_known_point_mm"], .1)
            self.assertLess(run["after"]["image_px"], .01)
            self.assertEqual(run["after"]["collision_mm"], 0)

    def test_wire_convention_and_ties(self):
        grid = segments(self.board)
        self.assertEqual(len(grid), 72)
        start, end = grid[1, 2]
        self.assertEqual(read_contact(start, grid)["fret"], 1)
        self.assertEqual(read_contact((start+end)/2, grid)["fret"], 2)
        self.assertEqual(read_contact(end, grid)["fret"], 2)
        invalid = deepcopy(self.board)
        invalid["fret_wire_points_mm"].pop(0)
        with self.assertRaises(ValueError):
            segments(invalid)

    def test_can_change_nearest_string_from_image_evidence(self):
        # Synthetic. Starting on string 1, the target projects onto string 2.
        p = np.array([0., 0., 400.])
        q = p + [0, 8, 0]
        grid = {(s, 1): (x - [10, 0, 0], x + [10, 0, 0]) for s, x in enumerate([p, q], 1)}
        tip = {"point_mm": p, "hamer_target_pixel": pixels(q, self.camera)[0]}
        run = solve({"index": tip}, grid, self.camera, (p, [0, 0, -1]))
        self.assertEqual(read_contact(p, grid)["string"], 1)
        self.assertEqual(read_contact(run["after"]["point_mm"], grid)["string"], 2)

    def test_pilot_contract(self):
        original = deepcopy(self.hand)
        result = refine(self.hand, self.board, self.camera)
        self.assertEqual(self.hand, original)
        check_frame(self.hand["sample_id"], self.camera, result)
        self.assertEqual(result["hypothesis_count"], 4 * 72)
        self.assertLess(result["after"]["contact_mm"], result["before"]["contact_mm"])
        self.assertNotIn("collision_mm", result["after"])
        changed = result["selected_contact"]["finger"]
        for name, tip in self.hand["fingertips"].items():
            new = result["fingertips"][name]
            self.assertEqual(new["vertex_index"], tip["vertex_index"])
            self.assertEqual(new["hamer_target_pixel"], tip["hamer_target_pixel"])
            if name != changed:
                self.assertEqual(new, tip)
        self.assertEqual(result["mesh_diagnostics"]["contour_samples"], 0)

    def test_mesh_contact_and_image_alignment(self):
        image = cv2.imread("data/guitar/frames/" + self.hand["sample_id"], cv2.IMREAD_GRAYSCALE)
        result = refine(self.hand, self.board, self.camera, image)
        before = np.asarray(self.hand["vertices_mm"])
        after = np.asarray(result["vertices_mm"])
        self.assertEqual(result["faces"], self.hand["faces"])
        self.assertEqual(before.shape, after.shape)
        for tip in result["fingertips"].values():
            vertex = after[tip["vertex_index"]]
            np.testing.assert_allclose(vertex, tip["point_mm"])
            np.testing.assert_allclose(pixels(vertex, self.camera)[0], tip["projected_pixel"])
        stats = result["mesh_diagnostics"]
        pad = stats["pad_indices"]
        origin, normal = plane(self.board)
        self.assertLess(((before[pad]-origin) @ normal).min(), -1)
        self.assertGreaterEqual(((after[pad]-origin) @ normal).min(), -1e-6)
        self.assertLess(result["pose_contact"]["distance_mm"], .5)
        self.assertGreater(stats["contour_samples"], 2)
        self.assertLess(stats["contour_rms_after_px"], stats["contour_rms_before_px"])
        self.assertLess(stats["active_projection_rms_shift_px"], 6)
        self.assertLess(stats["max_abs_edge_strain"], .16)
        static = np.ones(len(before), dtype=bool)
        static[stats["active_indices"]] = False
        np.testing.assert_array_equal(before[static], after[static])
        self.assertGreater(np.count_nonzero(np.linalg.norm(after-before, axis=1) > 1), 10)
        # A collapsed or reversed face would make the two face normals non-aligned.
        def normals(xyz):
            a, b, c = xyz[np.array(result["faces"])].transpose(1, 0, 2)
            return np.cross(b-a, c-a)
        self.assertTrue(((normals(before)*normals(after)).sum(1) > 0).all())
        with TemporaryDirectory() as tmp:
            write_comparison(Path(tmp), self.hand, result, self.board, self.camera)
            viewer = (Path(tmp)/"comparison.html").read_text(encoding="utf-8")
            self.assertNotIn("__MESH_DATA__", viewer)
            self.assertNotIn("reference.json", viewer)

    def test_wrong_string_on_plane_and_metric_exclusions(self):
        # Synthetic poses on the pilot grid. Deliberately contradictory cached
        # pixels and optimizer choice must have no effect on evaluation.
        baseline = deepcopy(self.hand)
        refined = deepcopy(self.hand)
        grid = segments(self.board)
        for s, pose in enumerate([baseline, refined], 1):
            pose["fingertips"]["index"]["point_mm"] = np.mean(grid[s, 1], axis=0)
        refined["selected_contact"] = dict(finger="index", string=1, fret=1)
        ref = dict(sample_id=baseline["sample_id"], finger="index", string=1, fret=1,
                   contact_status="verified", pixel_status="verified",
                   fingertip_pixel=pixels(baseline["fingertips"]["index"]["point_mm"], self.camera)[0])
        row = compare(ref, baseline, refined, self.board, self.camera)
        self.assertAlmostEqual(row["refined"]["signed_string_plane_mm"], 0)
        self.assertTrue(row["baseline"]["exact_match"])
        self.assertFalse(row["refined"]["exact_match"])
        report = summarize([row, dict(sample_id="missing.png", reason="pending")])
        self.assertEqual(report["regressions"], [ref["sample_id"]])
        self.assertEqual(report["baseline"]["accuracy"], 1)
        self.assertEqual(report["refined"]["accuracy"], 0)
        self.assertEqual(report["baseline"]["median_error_px"], 0)
        self.assertGreater(report["refined"]["median_error_px"], 0)
        ref["contact_status"] = "tentative"
        report = summarize([compare(ref, baseline, refined, self.board, self.camera)])
        self.assertEqual(report["contact_n"], 0)
        self.assertIsNone(report["baseline"]["accuracy"])
        self.assertEqual(report["pixel_n"], 1)
        ref["pixel_status"] = "approximate"
        self.assertEqual(summarize([compare(ref, baseline, refined, self.board, self.camera)])["pixel_n"], 0)
        refined["fingertips"]["index"]["vertex_index"] += 1
        with self.assertRaises(ValueError):
            compare(ref, baseline, refined, self.board, self.camera)


if __name__ == "__main__":
    unittest.main()
