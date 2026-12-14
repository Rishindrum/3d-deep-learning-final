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
from chord_selection import OPEN_CHORD_SHAPES, choose_contacts, guess_chord, position_scores, ranked_strings
from evaluate_contact import compare, compare_chord, pixels, summarize, summarize_chords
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

    def test_joint_mesh_refinement_on_chord_frame(self):
        folder = HAMER / "02_C1"
        hand = read_json(folder / "baseline_hand.json")
        board = read_json(folder / "fretboard.json")
        grid = segments(board)
        # Smoke-test hypotheses from the baseline, with no held-out labels.
        contacts = []
        for finger in ("index", "middle", "ring"):
            nearest = read_contact(np.asarray(hand["fingertips"][finger]["point_mm"]), grid)
            contacts.append(dict(finger=finger, string=nearest["string"], fret=nearest["fret"]))
        image = cv2.imread("data/guitar/frames/" + hand["sample_id"], cv2.IMREAD_GRAYSCALE)
        result = refine(hand, board, self.camera, image, contacts=contacts)
        self.assertEqual(result["selected_contacts"], contacts)
        self.assertEqual(result["contact_source"], "supplied")
        self.assertEqual(result["faces"], hand["faces"])
        before = np.asarray(hand["vertices_mm"])
        after = np.asarray(result["vertices_mm"])
        origin, normal = plane(board)
        active = set()
        for name, details in result["contact_diagnostics"].items():
            self.assertLess(details["after"]["contact_mm"], details["before"]["contact_mm"])
            stats = result["mesh_diagnostics"]["fingers"][name]
            self.assertFalse(active.intersection(stats["active_indices"]))
            active.update(stats["active_indices"])
            self.assertGreaterEqual(((after[stats["pad_indices"]]-origin) @ normal).min(), -1e-6)
        fixed = sorted(set(range(len(before))) - active)
        np.testing.assert_array_equal(before[fixed], after[fixed])
        for name, tip in result["fingertips"].items():
            np.testing.assert_allclose(tip["point_mm"], after[tip["vertex_index"]])
            if name not in result["contact_diagnostics"]:
                self.assertEqual(tip, hand["fingertips"][name])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            refine(hand, board, self.camera, contacts=[contacts[0], contacts[0]])

    def test_chord_metrics_use_nearest_segments_and_complete_labels(self):
        grid = segments(self.board)
        baseline, refined = deepcopy(self.hand), deepcopy(self.hand)
        contacts = [
            dict(finger=finger, string=string, fret=1, contact_status="verified",
                 pixel_status="unavailable")
            for finger, string in (("index", 1), ("middle", 2))
        ]
        for contact in contacts:
            finger, string = contact["finger"], contact["string"]
            baseline["fingertips"][finger]["point_mm"] = np.mean(grid[string, 1], axis=0)
        refined["fingertips"]["index"]["point_mm"] = np.mean(grid[1, 1], axis=0)
        refined["fingertips"]["middle"]["point_mm"] = np.mean(grid[3, 1], axis=0)
        refined["selected_contacts"] = contacts
        ref = dict(sample_id=self.hand["sample_id"], contacts=contacts, contacts_complete=True)
        row = compare_chord(ref, baseline, refined, self.board, self.camera)
        report = summarize_chords([row])
        self.assertEqual(report["contact_n"], 2)
        self.assertEqual(report["chord_n"], 1)
        self.assertEqual(report["refined"]["contact_accuracy"], .5)
        self.assertEqual(row["exact_match"], dict(baseline=True, refined=False))
        ref["contacts_complete"] = False
        self.assertIsNone(compare_chord(ref, baseline, refined, self.board, self.camera)["exact_match"]["refined"])

    def test_automatic_assignment_infers_strings_frets_and_free_fingers(self):
        keys = [(s, f) for s in (1, 2, 3) for f in (1, 2)]
        projected = np.array([[[20*(f-1), 10*s], [20*f, 10*s]] for s, f in keys])
        fingers = ("index", "little", "middle", "ring")
        points = np.array([[9, 14], [9, 60], [9, 10], [31, 30]])
        energy = np.zeros((4, 6))
        scores, gaps = position_scores(points, keys, projected, energy)
        options = ranked_strings(keys, scores, gaps, energy)
        _, choices = choose_contacts(fingers, options)
        self.assertEqual([(r["finger"], r["string"], r["fret"]) for r in choices],
                         [("index", 2, 1), ("middle", 1, 1), ("ring", 3, 2)])
        self.assertEqual(len(choose_contacts(fingers, options, 2)[1]), 2)
        self.assertEqual(choose_contacts(fingers, options, 0)[1], [])
        with self.assertRaisesRegex(ValueError, "distinct strings"):
            choose_contacts(fingers, options, 4)

    def test_shape_can_recover_a_supported_chords_uncertain_third_contact(self):
        fingers = ("index", "little", "middle", "ring")
        keys = [(s, f) for s in range(1, 7) for f in range(1, 4)]
        scores = np.full((len(fingers), len(keys)), 4.)
        for finger, string, fret in OPEN_CHORD_SHAPES["A major"][:2]:
            scores[fingers.index(finger), keys.index((string, fret))] = .2
        score_r, pos = fingers.index("ring"), keys.index((1, 2))
        scores[score_r, pos] = .5
        scores[score_r, keys.index((2, 2))] = .72
        energy = np.zeros_like(scores)
        winner, ranked = guess_chord(fingers, keys, scores, scores, energy)
        self.assertEqual(winner["chord"], "A major")
        self.assertEqual(winner["anchors"], 2)
        self.assertEqual((winner["contacts"][-1]["string"], winner["contacts"][-1]["fret"]), (2, 2))
        self.assertEqual({result["shape"] for result in ranked},
                         {name for name, contacts in OPEN_CHORD_SHAPES.items()
                          if all(fret <= 3 for _, _, fret in contacts)})
        self.assertTrue(any(result["fret_offset"] > 0 for result in ranked))
        scores[fingers.index("middle")] = 4.
        scores[score_r, pos] = 4.
        self.assertIsNone(guess_chord(fingers, keys, scores, scores, energy)[0])

    def test_shape_search_transposes_two_and_four_finger_chords(self):
        fingers = ("index", "little", "middle", "ring")
        keys = [(s, f) for s in range(1, 7) for f in range(1, 13)]
        projected = np.array([[[30*(f-1), 16*s], [30*f, 16*s]] for s, f in keys])
        for shape, offset, chord in (("E minor", 0, "E minor"), ("E minor", 3, "G minor"),
                                     ("B 7", 4, "Eb 7")):
            with self.subTest(shape=shape, offset=offset):
                expected = [(finger, string, fret + offset) for finger, string, fret in OPEN_CHORD_SHAPES[shape]]
                targets = np.full((len(fingers), 2), -100.)
                for finger, string, fret in expected:
                    targets[fingers.index(finger)] = projected[keys.index((string, fret))].mean(axis=0)
                energy = np.zeros((len(fingers), len(keys)))
                scores, gaps = position_scores(targets, keys, projected, energy)
                winner, ranked = guess_chord(fingers, keys, scores, gaps, energy)
                self.assertEqual((winner["shape"], winner["fret_offset"], winner["chord"]), (shape, offset, chord))
                self.assertEqual([(c["finger"], c["string"], c["fret"]) for c in winner["contacts"]], expected)
                self.assertTrue(all(c["fret"] <= 12 for row in ranked for c in row["contacts"]))
                keep = (1, 12)
                subset = [j for j, key in enumerate(keys) if key != keep]
                _, sparse = guess_chord(fingers, [keys[j] for j in subset], scores[:, subset],
                                        gaps[:, subset], energy[:, subset])
                self.assertTrue(all((c["string"], c["fret"]) != keep for row in sparse for c in row["contacts"]))

    def test_extended_vocabulary_recovers_distinct_and_ambiguous_fingerings(self):
        fingers = ("index", "middle", "ring", "little")
        keys = [(s, f) for s in range(1, 7) for f in range(1, 13)]
        cases = (
            ("B diminished", 3, {"D diminished"},
             (("index", 5, 5), ("middle", 4, 6), ("ring", 2, 6), ("little", 3, 7))),
            ("E minor", 2, {"F# minor"}, (("index", 5, 4), ("middle", 4, 4))),
            ("F major", 0, {"F major", "F maj7"}, (("index", 2, 1), ("middle", 3, 2), ("ring", 4, 3))),
        )
        for shape, offset, chords, contacts in cases:
            with self.subTest(shape=shape, offset=offset):
                scores = np.full((len(fingers), len(keys)), 8.)
                for finger, string, fret in contacts:
                    scores[fingers.index(finger), keys.index((string, fret))] = 0.
                winner, _ = guess_chord(fingers, keys, scores, scores, np.zeros_like(scores))
                self.assertEqual(winner["fret_offset"], offset)
                self.assertEqual({winner["chord"], *winner["equivalent_chords"]}, chords)
                self.assertEqual({(c["finger"], c["string"], c["fret"]) for c in winner["contacts"]}, set(contacts))

    def test_no_contact_preserves_mesh_and_exports_comparison(self):
        hand = deepcopy(self.hand)
        for tip in hand["fingertips"].values():
            tip["hamer_target_pixel"] = [0, 0]
        result = refine(hand, self.board, self.camera, automatic_chord=True)
        self.assertEqual(result["selected_contacts"], [])
        self.assertEqual(result["vertices_mm"], hand["vertices_mm"])
        self.assertEqual(result["fingertips"], hand["fingertips"])
        self.assertEqual(result["contact_source"], "automatic_chord")
        with TemporaryDirectory() as tmp:
            write_comparison(Path(tmp), hand, result, self.board, self.camera)
            self.assertIn('"contact_count":0', (Path(tmp)/"comparison.html").read_text(encoding="utf-8"))

    def test_complete_chord_labels_count_extra_and_missed_automatic_contacts(self):
        reference = dict(sample_id=self.hand["sample_id"], contacts_complete=True, contacts=[
            dict(finger="index", string=2, fret=1, contact_status="verified", pixel_status="unavailable"),
            dict(finger="middle", string=4, fret=2, contact_status="verified", pixel_status="unavailable"),
        ])
        refined = dict(self.hand, contact_source="automatic_chord",
                       contact_selection=dict(requested_count=None),
                       selected_contacts=[dict(finger="index", string=2, fret=1),
                                          dict(finger="ring", string=5, fret=3)])
        row = compare_chord(reference, self.hand, refined, self.board, self.camera)
        self.assertEqual(row["selection"], dict(correct=1, extra=1, missed=1,
                                                exact_match=False, count_supplied=False))
        self.assertEqual(summarize_chords([row])["automatic_selection"]["inferred_count"]["missed"], 1)
        reference["contacts_complete"] = False
        self.assertNotIn("selection", compare_chord(reference, self.hand, refined, self.board, self.camera))


if __name__ == "__main__":
    unittest.main()
