import tempfile
import unittest
from pathlib import Path

import numpy as np

from handcontact.pianovam_data import KEY_X, PITCHES, notes, split_records
from handcontact.pianovam_experiment import load_clip, model_input
from handcontact.pianovam_metrics import curves, match_events, report


class PianoVAMTest(unittest.TestCase):
    def test_note_parse_and_keyboard_geometry(self):
        event = b"# onset\tkey_offset\tframe_offset\tnote\tvelocity\n0.05\t0.2\t0.2\t60\t50\n"
        np.testing.assert_array_equal(notes(event), [[3, 39]])
        lookup = dict(zip(PITCHES, KEY_X, strict=True))
        self.assertEqual(lookup[21], 0.5)
        self.assertEqual(lookup[60], 23.5)
        self.assertEqual(lookup[61], 24)
        self.assertEqual(lookup[108], 51.5)

    def test_performer_isolation(self):
        rows = {
            "0": ("v", "valid", "abc"),
            "1": ("t", "train", "abc"),
            "2": ("u", "train", "def"),
            "3": ("test", "test", "ghi"),
        }
        index = [f"Fingering_GT/{name}.tsv" for name, _, _ in rows.values()]
        metadata = {
            k: dict(record_time=name, split=split, P1_name=performer)
            for k, (name, split, performer) in rows.items()
        }
        result = {r["record_time"]: r["group"] for r in split_records(index, metadata)}
        self.assertEqual(result, {"v": "valid", "t": "excluded", "u": "train", "test": "test"})

    def test_stream_labels_and_single_frame_control(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "clip.npz"
            frames = np.broadcast_to(np.arange(10)[None, :, None], (19, 10, 6))
            np.savez(path, start=10, frames=frames, midi=np.empty((0, 2)), labels=np.empty((0, 3)))
            clip = load_clip(path)
        np.testing.assert_array_equal(clip.frames[0, :, 0], [5, 6, 7, 8, 9, 0, 1, 2, 3, 4])
        x = np.ones((1, 7, 7))
        static = np.zeros((1, 3), np.float32)
        single = model_input(x, static, "single_frame")
        x[0, 2] = 9
        np.testing.assert_array_equal(single, model_input(x, static, "single_frame"))
        self.assertFalse(np.array_equal(single, model_input(x, static, "ordered_window")))

    def test_matching_and_no_onset_false_positives(self):
        example = {
            "part": dict(
                midi=[[10, 42], [10, 45]],
                peaks=[(0.8, 10, 42, 5), (0.7, 12, 42, 5), (0.5, 27, 45, 1)],
                assignment=[
                    dict(
                        frame=10,
                        key=63,
                        digit=5,
                        predicted_digit=5,
                        predicted_key=63,
                        digit_given_key=5,
                    )
                ],
            )
        }
        event, total = match_events(example)
        self.assertEqual([row[-1] for row in event], [10, None, None])
        self.assertEqual(total, 2)
        _, _, _, _, ap = curves(event, total)
        self.assertAlmostEqual(ap, 0.5)
        score = report(example, 0.5)
        self.assertEqual(score["no_onset_false_positives"], 1)
        self.assertEqual(score["near_onset_false_positives"], 1)
        self.assertEqual(score["timed_joint_recall"], 1)
