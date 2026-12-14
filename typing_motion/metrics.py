"""Offline matching of ranked detections, one recording at a time."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .model import STEP_MS


def supported(tracks, refs):
    ticks = np.rint(refs[:, 0] / STEP_MS).astype(int)
    ok = (ticks >= 0) & (ticks < len(tracks.t))
    ok[ok] &= tracks.valid[ticks[ok]]
    return refs[ok]


def ranked(peaks):
    score, time, key, digit = peaks.T
    return peaks[np.lexsort((digit, key, time, -score))]


@dataclass
class Curve:
    # Cumulatives are stored at distinct score thresholds, including all ties.
    scores: np.ndarray
    count: np.ndarray
    hits: np.ndarray
    total: int

    @property
    def ap(self):
        return float(np.sum(np.diff(self.hits, prepend=0) * self.hits / self.count) / self.total)

    def fp_at_recall(self, target=.4):
        goal = target * self.total
        j = np.searchsorted(self.hits, goal)
        if j == len(self.hits):
            return None
        before, fp = (self.hits[j-1], self.count[j-1]-self.hits[j-1]) if j else (0, 0)
        fraction = (goal - before) / (self.hits[j] - before)
        return float(fp + fraction * (self.count[j] - self.hits[j] - fp))


def match(rows, refs, tolerance):
    """Rows are ranked for a single session. Never pool recordings for matching."""
    if not len(refs):
        raise ValueError("AP needs at least one supported reference")
    buckets = defaultdict(list)
    for index, (time, key, _) in enumerate(refs):
        for b in range(int(time // tolerance)-1, int(time // tolerance)+2):
            buckets[key, b].append((int(time), index))
    used = set()
    matched = np.full(len(rows), -1)
    for i, (_, time, key, _) in enumerate(rows):
        nearby = buckets.get((key, int(time // tolerance)))
        if nearby:
            winner = min(((abs(time-t), t, j) for t, j in nearby if j not in used
                          and abs(time-t) <= tolerance + 1e-8), default=None)
            if winner is not None:
                matched[i] = winner[2]
                used.add(winner[2])
    ends = np.flatnonzero(np.diff(rows[:, 0], append=-np.inf))
    curve = Curve(rows[ends, 0], ends+1, np.cumsum(matched >= 0)[ends], len(refs))
    return curve, matched


def choose_threshold(curves, target=.4):
    """Highest pooled out-of-fold cutoff meeting mean per-person recall."""
    scores = np.concatenate([c.scores for c in curves])
    gains = np.concatenate([np.diff(c.hits, prepend=0) / c.total for c in curves])
    order = np.argsort(-scores, kind="stable")
    ends = np.flatnonzero(np.diff(scores[order], append=-np.inf))
    recall = np.cumsum(gains[order])[ends] / len(curves)
    if not len(recall):
        raise ValueError("No predictions on training folds")
    j = int(np.searchsorted(recall, target-1e-12))
    reached = j < len(recall)
    j = min(j, len(recall)-1)
    return dict(cutoff=float(scores[order[ends[j]]]), reached=reached, recall=float(recall[j]))


def evaluate(rows, refs, minutes, cutoff, tolerance):
    curve, matched = match(rows, refs, tolerance)
    n = int((rows[:, 0] >= cutoff).sum())
    ok = matched[:n] >= 0
    tp = int(ok.sum())
    truth = refs[matched[:n][ok]]
    hits = rows[:n][ok]
    labeled = int((refs[:, 2] >= 0).sum())
    joint = int((truth[:, 2] == hits[:, 3]).sum())
    errors = np.abs(hits[:, 1] - truth[:, 0])
    fp = rows[:n][~ok]
    times = np.sort(refs[:, 0])
    empty = (np.searchsorted(times, fp[:, 1]-100-1e-8) ==
             np.searchsorted(times, fp[:, 1]+100+1e-8, side="right"))
    matched_fp = curve.fp_at_recall()
    return dict(ap=curve.ap, precision=tp/n if n else 0., recall=tp/len(refs),
                fp_min=(n-tp)/minutes, median_ms=float(np.median(errors)) if tp else None,
                joint_recall=joint/labeled if labeled else None, tp=tp, fp=n-tp, joint=joint,
                fp_far=int(empty.sum()), missed=len(refs)-tp,
                fp_min_at_40=matched_fp/minutes if matched_fp is not None else None)
