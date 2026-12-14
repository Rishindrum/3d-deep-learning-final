"""Score reference-onset assignments and MIDI activation peaks."""

import numpy as np
from scipy.ndimage import maximum_filter1d

from .pianovam_data import FPS, STEP


def assignments(video, frame, digit, key, score):
    """Return one row per manual event, including missing candidates."""
    best_pair = {}
    best_digit = {}
    for f, d, k, s in zip(frame, digit, key, score, strict=True):
        if f not in best_pair or s > best_pair[f][0]:
            best_pair[f] = (s, d, k)
        if (f, k) not in best_digit or s > best_digit[f, k][0]:
            best_digit[f, k] = (s, d)
    rows = []
    for t, k, d in video.labels:
        _, predicted_digit, pitch = best_pair.get(t, (0, -1, -1))
        _, known_key_digit = best_digit.get((t, k), (0, -1))
        rows.append(
            dict(
                frame=int(t),
                key=int(k + 21),
                digit=int(d),
                predicted_key=int(pitch + 21) if pitch >= 0 else None,
                predicted_digit=int(predicted_digit),
                digit_given_key=int(known_key_digit),
            )
        )
    return rows


def peaks(video, frame, digit, key, score):
    """Collapse digit candidates, then retain one key peak in a 7-frame neighborhood."""
    dense = np.full((len(video.frames) - 2 * STEP[-1], 88), -np.inf)
    which = np.full(dense.shape, -1)
    for f, d, k, s in zip(frame - video.start, digit, key, score, strict=True):
        if s > dense[f, k]:
            dense[f, k], which[f, k] = s, d
    maximum = maximum_filter1d(dense, size=7, axis=0, mode="constant", cval=-np.inf)
    f, k = np.where((dense == maximum) & np.isfinite(dense))
    recent = np.full(88, -10)
    out = []
    for i, j in zip(f, k, strict=True):
        if i - recent[j] > 3:
            out.append((float(dense[i, j]), int(i + video.start), int(j), int(which[i, j])))
            recent[j] = i
    return out


def match_events(result):
    """Greedy confidence ranking. Each reference MIDI event can be matched once."""
    pool, total, matched = [], 0, {}
    for recording, row in result.items():
        total += len(row["midi"])
        for t, k in row["midi"]:
            matched.setdefault((recording, k), []).append(t)
        pool.extend((s, recording, t, k, d) for s, t, k, d in row["peaks"])
    scored = []
    for s, recording, frame, key, digit in sorted(pool, key=lambda r: -r[0]):
        ref = matched.get((recording, key), [])
        closest = min(ref, key=lambda t: abs(t - frame), default=None)
        if closest is not None and abs(closest - frame) <= 3:
            ref.remove(closest)
        else:
            closest = None
        scored.append((s, recording, frame, key, digit, closest))
    return scored, total


def curves(events, total):
    if not total or not events:
        raise ValueError("Expected reference MIDI and activation candidates")
    hit = np.array([r[-1] is not None for r in events])
    score = np.array([r[0] for r in events])
    cutoff = np.r_[np.flatnonzero(score[1:] != score[:-1]), len(score) - 1]
    tp = np.cumsum(hit)[cutoff]
    precision = tp / (cutoff + 1)
    recall = tp / total
    f1 = 2 * tp / (total + cutoff + 1)
    return score[cutoff], precision, recall, f1, float(np.diff(np.r_[0, recall]) @ precision)


def report(result, threshold):
    events, total = match_events(result)
    _, _, _, _, ap = curves(events, total)
    kept = [e for e in events if e[0] >= threshold]
    hits = [e for e in kept if e[-1] is not None]
    onset_frames = {rec: np.asarray(row["midi"])[:, 0] for rec, row in result.items()}
    no_onset = sum(
        t is None and not np.any(np.abs(onset_frames[rec] - frame) <= 3)
        for _, rec, frame, _, _, t in kept
    )
    labels = {
        (rec, r["frame"], r["key"] - 21, r["digit"])
        for rec, row in result.items()
        for r in row["assignment"]
    }
    # Co-occurring notes at a frame allow multiple correct finger assignments.
    correct = sum((rec, t, k, d) in labels for _, rec, _, k, d, t in hits)
    assignments = [r for row in result.values() for r in row["assignment"]]
    finger = [r["digit_given_key"] == r["digit"] for r in assignments]
    exact = [
        r["predicted_digit"] == r["digit"] and r["predicted_key"] == r["key"] for r in assignments
    ]
    key = [r["predicted_key"] == r["key"] for r in assignments]
    return dict(
        midi_notes=total,
        manual_notes=len(assignments),
        detections=len(kept),
        matches=len(hits),
        no_onset_false_positives=no_onset,
        near_onset_false_positives=len(kept) - len(hits) - no_onset,
        ap=ap,
        precision=len(hits) / max(1, len(kept)),
        recall=len(hits) / total,
        f1=2 * len(hits) / (len(kept) + total),
        timed_joint_recall=correct / len(assignments),
        median_error_ms=float(np.median([abs(t1 - t2) for _, _, t1, _, _, t2 in hits]) * 1000 / FPS)
        if hits
        else None,
        key_at_onset=float(np.mean(key)),
        joint_at_onset=float(np.mean(exact)),
        finger_given_key_onset=float(np.mean(finger)),
    )
