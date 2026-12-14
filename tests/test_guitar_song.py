"""Regression coverage for repeated pitch and onset alignment."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.io import wavfile

from scripts.run_guitar_audio import RATE
from scripts.run_guitar_song import estimate_events


class GuitarSongTest(unittest.TestCase):
    def test_repeated_note_counts_twice_without_pre_attack_duplicate(self):
        track = np.zeros(3 * RATE)
        notes = ((0.18, 65), (0.73, 65), (1.50, 67), (2.19, 66))
        for onset, midi in notes:
            t = np.arange(round(0.37 * RATE)) / RATE
            frequency = 440 * 2 ** ((midi - 69) / 12)
            clip = (
                0.43
                * np.sin(2 * np.pi * frequency * t)
                * np.minimum(80 * t, 1)
                * np.exp(-5 * t)
            )
            first = round(onset * RATE)
            track[first : first + len(clip)] = clip
        with TemporaryDirectory() as folder:
            path = Path(folder) / "pitch-audio.wav"
            wavfile.write(path, RATE, np.rint(track * 32767).astype(np.int16))
            events = estimate_events(path)
        self.assertEqual(
            [event["midi"] for event in events], [midi for _, midi in notes]
        )
        for event, (onset, _) in zip(events, notes, strict=True):
            self.assertAlmostEqual(event["start"], onset, delta=0.025)
