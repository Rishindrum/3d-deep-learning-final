"""Synthetic fixtures exercise benchmark invariants without the research archive."""
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from typing_motion.data import (AXES, clock_audit, prepare_record, resample, split_ids,
                                uid, unix_ms)
from typing_motion.experiment import export
from typing_motion.metrics import choose_threshold, match, ranked, supported
from typing_motion.model import (METHODS, Observation, Plane, Tracks, fit_models,
                                 inputs, peaks, predict)


class TypingMotionTest(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(uid(" 5307 "), "005307")
        self.assertEqual(uid(5307), "005307")
        for bad in ("0053077", "5307.0", "-5307", ""):
            with self.assertRaises(ValueError):
                uid(bad)

    def test_split_by_person(self):
        groups = split_ids([*reversed(range(30)), "000001"])
        self.assertEqual([len(x) for x in groups.values()], [18, 6, 6])
        self.assertEqual(len(set().union(*groups.values())), 30)
        self.assertEqual(groups["validation"][0], "000018")
        self.assertEqual(groups["test"][0], "000024")
        with self.assertRaises(ValueError):
            split_ids(range(29))

    def test_units_and_clock(self):
        ts = unix_ms([1450000000.123, 1450000000.127])
        self.assertEqual(ts.tolist(), [1450000000123, 1450000000127])
        with self.assertRaises(ValueError):
            unix_ms(ts)
        audit = clock_audit([(12, 'A'), (12, 'D')], [(13, 'a', ''), (14, 'a', '')])
        self.assertEqual((audit["paired"], audit["unmatched_motion"], audit["unmatched_log"]),
                         (1, 1, 1))
        self.assertEqual(audit["median_signed_ms"], -1.)

    def test_exact_grid_endpoint(self):
        raw = np.array([0, 248750])
        grid, _, visible = resample(raw, np.ones((2, 10, 3)), np.ones((2, 10), bool))
        self.assertEqual(grid[-1], raw[-1])
        self.assertTrue(visible[-1].all())
        self.assertFalse(visible[1:-1].any())

    def test_gaps_and_unsupported(self):
        raw = np.r_[np.arange(0, 300, 4), np.arange(400, 800, 4)]
        obs = Observation(*resample(raw, np.ones((len(raw), 10, 3)),
                                    np.ones((len(raw), 10), bool)))
        tr = Tracks(obs, Plane(np.zeros((26, 3)), np.zeros(3), np.eye(3), 1))
        refs = np.array([[0, 2, 3], [150, 2, 3], [350, 2, 3], [440, 2, 3],
                         [600, 2, 3], [850, 2, 3]])
        self.assertEqual(supported(tr, refs)[:, 0].tolist(), [150, 600])

    def test_matching_and_ap(self):
        refs = np.array([[100, 0, 1], [200, 0, 0], [100, 1, 0]])
        rows = ranked(np.array([[.7, 150, 0, 1], [.6, 110, 0, 1], [.5, 110, 1, 0],
                                [.4, 275, 0, 0]]))
        curve, labels = match(rows, refs, 50)
        self.assertEqual(labels.tolist(), [0, -1, 2, -1])
        self.assertAlmostEqual(curve.ap, (1+2/3)/3)
        self.assertEqual(match(rows, refs, 100)[1].tolist(), [0, 1, 2, -1])
        self.assertIsNone(curve.fp_at_recall(.9))
        self.assertFalse(choose_threshold([curve], .9)["reached"])
        self.assertEqual(choose_threshold([curve])["cutoff"], .5)

    def test_score_ties_and_group_weights(self):
        rows = ranked(np.array([[.6, 10, 1, 0], [.6, 10, 0, 0]]))
        self.assertEqual(rows[0, 2], 0)
        short = match(rows, np.array([[10, 0, 0]]), 50)[0]
        self.assertEqual(short.ap, .5)
        long = match(rows, np.zeros((10, 3), int), 50)[0]
        self.assertAlmostEqual(choose_threshold([short, long])["recall"], .55)

    def test_peaks_and_schema(self):
        scores = np.full((10, 26), -np.inf)
        scores[[0, 3, 4, 8], 2] = [3, 3, 2, 1]
        rows = peaks(np.arange(10), scores, np.full(scores.shape, 9))
        self.assertEqual(rows[:, 1].tolist(), [0, 8])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "rows.jsonl"
            export(path, "synthetic", rows)
            self.assertEqual(json.loads(path.read_text().splitlines()[0]),
                             dict(score=3, digit=5, target_id="C", hand="R",
                                  recording_id="synthetic", time_ms=0))

    def test_ablation_inputs(self):
        x = np.random.default_rng(4).normal(size=(5, 7, 6)).astype('f')
        single = inputs(x, "single").reshape(x.shape).numpy()
        self.assertFalse(single[..., 4].any())
        np.testing.assert_array_equal(single[:, 0], single[:, -1])
        no_height = inputs(x, "no_height").reshape(x.shape).numpy()
        self.assertFalse(no_height[..., 3].any())
        np.testing.assert_array_equal(no_height[..., 4], x[..., 4])

    def test_reference_shuffle_cannot_change_inference(self):
        # Change the raw key annotations and shuffle log fields before stripping.
        raw = "metadata\n\n" + "\t".join(["uid", "time", "key_symbol", "text"] + AXES) + "\n"
        for i in range(151):
            symbol = {50: "A", 100: "B"}.get(i, "")
            raw += f"1\t1450000000.{4*i:03}\t{symbol}\tunused" + "\t0.01"*30 + "\n"
        log = ("input_time\tkey_symbol\tfinger\n1450000000.200\tA\tL_Index\n"
               "1450000000.400\tB\tR_Ring\n")
        rng = np.random.default_rng(13)
        models = fit_models([(rng.normal(size=(20, 7, 6)).astype('f'), np.arange(20)%2)], 1)
        keys = np.array([[i%9*19., 0, i//9*19.] for i in range(26)])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("observations", "references"):
                (root / name).mkdir()
            results, labels = [], []
            for i in ("0", "1"):
                prepare_record(io.BytesIO(raw.encode()), io.BytesIO(log.encode()), root, i)
                obs = Observation.read(root / "observations" / f"{i}.npz")
                self.assertAlmostEqual(obs.xyz_mm[0, 0, 0], 10.)
                tr = Tracks(obs, Plane.fit(keys, obs))
                predictions, mask = predict(tr, models)
                self.assertTrue((mask[tr.valid].sum(1) == 7).all())
                results.append(predictions)
                with np.load(root / "references" / f"{i}.npz") as f:
                    labels.append(f["events"])
                raw, log = [s.translate(str.maketrans("AB", "BA")) for s in (raw, log)]
                log = log.replace("L_Index", "tmp").replace("R_Ring", "L_Index").replace("tmp", "R_Ring")
            self.assertFalse(np.array_equal(*labels))
            for method in METHODS:
                self.assertGreater(len(results[0][method]), 0)
                np.testing.assert_array_equal(results[0][method], results[1][method])
