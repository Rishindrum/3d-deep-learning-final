"""Choose an ordinary chord's fretting contacts using geometry and image evidence."""

import numpy as np


SELECTION_SETTINGS = {
    "free_cost": 0.8**2,
    "min_string_spacing_px": 4.0,
    "fit_energy_weight": 0.10,
}


def segment_distances(points, endpoints):
    start, end = endpoints.transpose(1, 0, 2)
    axis = end - start
    fraction = ((points[:, None] - start) * axis).sum(-1) / np.maximum((axis**2).sum(-1), 1e-9)
    return np.linalg.norm(points[:, None] - start - fraction.clip(0, 1)[..., None] * axis, axis=-1)


def ranked_strings(targets, keys, projected, fit_energy):
    """Keep the best fret per finger and string, since a string is used at most once."""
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
    all_options = []
    for row, gaps, energy in zip(score, pixel_gap, fit_energy):
        by_string = {}
        for index in sorted(range(len(keys)), key=lambda i: (row[i], keys[i])):
            string, fret = keys[index]
            if string not in by_string:
                by_string[string] = dict(string=string, fret=fret, score=float(row[index]),
                                         image_gap_px=float(gaps[index]), fit_energy=float(energy[index]))
        all_options.append(list(by_string.values()))
    return all_options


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
