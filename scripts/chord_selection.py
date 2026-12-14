"""Choose an ordinary chord's fretting contacts using geometry and image evidence."""

import numpy as np


SELECTION_SETTINGS = {
    "free_cost": 0.8**2,
    "min_string_spacing_px": 4.0,
    "fit_energy_weight": 0.10,
}

# Standard three-finger open shapes in (finger, string, played fret) order.
# These are available to every frame. Frame IDs and reference labels do not enter the search.
OPEN_CHORD_SHAPES = {
    "A major": (("index", 4, 2), ("middle", 3, 2), ("ring", 2, 2)),
    "C major": (("index", 2, 1), ("middle", 4, 2), ("ring", 5, 3)),
    "D major": (("index", 3, 2), ("middle", 1, 2), ("ring", 2, 3)),
    "G major": (("index", 5, 2), ("middle", 6, 3), ("ring", 1, 3)),
}
MIN_SHAPE_ANCHORS = 2


def segment_distances(points, endpoints):
    start, end = endpoints.transpose(1, 0, 2)
    axis = end - start
    fraction = ((points[:, None] - start) * axis).sum(-1) / np.maximum((axis**2).sum(-1), 1e-9)
    return np.linalg.norm(points[:, None] - start - fraction.clip(0, 1)[..., None] * axis, axis=-1)


def position_scores(targets, keys, projected, fit_energy):
    settings = SELECTION_SETTINGS
    pixel_gap = segment_distances(targets, projected)
    midpoints = projected.mean(axis=1)
    distances = segment_distances(midpoints, projected)
    spacing = []
    for index, (string, fret) in enumerate(keys):
        neighbors = [j for j, (s, f) in enumerate(keys) if f == fret and abs(s - string) == 1]
        local = distances[index, neighbors].min() if neighbors else 0.0
        spacing.append(max(settings["min_string_spacing_px"], float(local)))
    score = (pixel_gap / spacing)**2 + settings["fit_energy_weight"] * np.log1p(fit_energy)
    return score, pixel_gap


def ranked_strings(keys, scores, pixel_gaps, fit_energy):
    """Keep the best fret per finger and string, since a string is used at most once."""
    all_options = []
    for row, gaps, energy in zip(scores, pixel_gaps, fit_energy, strict=True):
        by_string = {}
        for index in sorted(range(len(keys)), key=lambda i: (row[i], keys[i])):
            string, fret = keys[index]
            if string not in by_string:
                by_string[string] = dict(string=string, fret=fret, score=float(row[index]),
                                         image_gap_px=float(gaps[index]), fit_energy=float(energy[index]))
        all_options.append(list(by_string.values()))
    return all_options


def guess_chord(fingers, keys, scores, pixel_gaps, fit_energy):
    """Rank complete shapes using visual location, finger arrangement, and 3D fit."""
    finger_rows = {finger: i for i, finger in enumerate(fingers)}
    target_columns = {target: j for j, target in enumerate(keys)}
    guesses = []
    for chord, shape in OPEN_CHORD_SHAPES.items():
        if any(finger not in finger_rows or (string, fret) not in target_columns
               for finger, string, fret in shape):
            continue
        choices = []
        for finger, string, fret in shape:
            i, j = finger_rows[finger], target_columns[string, fret]
            choices.append(dict(finger=finger, string=string, fret=fret, score=float(scores[i, j]),
                                image_gap_px=float(pixel_gaps[i, j]), fit_energy=float(fit_energy[i, j])))
        costs = np.array([choice["score"] for choice in choices])
        anchors = int((costs < SELECTION_SETTINGS["free_cost"]).sum())
        # Reduce the effect of one badly localized or occluded fingertip.
        cost = float(np.log1p(costs).mean())
        guesses.append(dict(chord=chord, cost=cost, anchors=anchors, contacts=choices))
    guesses.sort(key=lambda guess: (guess["cost"], guess["chord"]))
    winner = next((guess for guess in guesses if guess["anchors"] >= MIN_SHAPE_ANCHORS), None)
    return winner, guesses


def choose_contacts(fingers, options, contact_count=None):
    """Minimize total contact/free cost with one candidate per string and finger."""
    if contact_count is not None and not 0 <= contact_count <= len(fingers):
        raise ValueError(f"Contact count must be between 0 and {len(fingers)}")
    free_cost = SELECTION_SETTINGS["free_cost"]
    states = {0: (0.0, [])}
    for finger, candidates in zip(fingers, options, strict=True):
        updated = {used: (cost + free_cost, choices) for used, (cost, choices) in states.items()}
        for used, (cost, choices) in states.items():
            for candidate in candidates:
                string = 1 << (candidate["string"] - 1)
                if used & string or (contact_count is None and candidate["score"] >= free_cost):
                    continue
                key = used | string
                score = cost + candidate["score"]
                if key not in updated or score < updated[key][0]:
                    updated[key] = (score, choices + [dict(finger=finger, **candidate)])
        states = updated
    eligible = [option for used, option in states.items()
                if contact_count is None or used.bit_count() == contact_count]
    if not eligible:
        raise ValueError("Could not assign the requested number of distinct strings")
    return min(eligible, key=lambda option: (option[0], len(option[1])))
