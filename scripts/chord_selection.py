"""Choose an ordinary chord's fretting contacts using geometry and image evidence."""

import numpy as np


SELECTION_SETTINGS = {
    "free_cost": 0.8**2,
    "min_string_spacing_px": 4.0,
    "fit_energy_weight": 0.10,
}

# Common chord shapes in (finger, string, fret relative to nut or capo) order.
# Only the effective fretted contacts are listed. Open and muted strings need no hand target.
OPEN_CHORD_SHAPES = {
    "A major": (("index", 4, 2), ("middle", 3, 2), ("ring", 2, 2)),
    "A minor": (("index", 2, 1), ("middle", 4, 2), ("ring", 3, 2)),
    "A 7": (("index", 4, 2), ("middle", 2, 2)),
    "A sus2": (("index", 4, 2), ("middle", 3, 2)),
    "A sus4": (("index", 4, 2), ("middle", 3, 2), ("ring", 2, 3)),
    "B 7": (("index", 4, 1), ("middle", 5, 2), ("ring", 3, 2), ("little", 1, 2)),
    "C major": (("index", 2, 1), ("middle", 4, 2), ("ring", 5, 3)),
    "C 7": (("index", 2, 1), ("middle", 4, 2), ("ring", 5, 3), ("little", 3, 3)),
    "C add9": (("index", 4, 2), ("middle", 5, 3), ("ring", 2, 3), ("little", 1, 3)),
    "D major": (("index", 3, 2), ("middle", 1, 2), ("ring", 2, 3)),
    "D minor": (("index", 1, 1), ("middle", 3, 2), ("ring", 2, 3)),
    "D 7": (("index", 2, 1), ("middle", 3, 2), ("ring", 1, 2)),
    "D sus2": (("index", 3, 2), ("ring", 2, 3)),
    "D sus4": (("index", 3, 2), ("ring", 2, 3), ("little", 1, 3)),
    "E major": (("index", 3, 1), ("middle", 5, 2), ("ring", 4, 2)),
    "E minor": (("middle", 5, 2), ("ring", 4, 2)),
    "E 7": (("index", 3, 1), ("middle", 5, 2)),
    "F major": (("index", 2, 1), ("middle", 3, 2), ("ring", 4, 3)),
    "G major": (("index", 5, 2), ("middle", 6, 3), ("ring", 1, 3)),
    "G 7": (("index", 1, 1), ("middle", 5, 2), ("ring", 6, 3)),
    "A maj7": (("index", 3, 1), ("middle", 4, 2), ("ring", 2, 2)),
    "A minor7": (("index", 2, 1), ("middle", 4, 2)),
    "A 6": (("index", 3, 2), ("middle", 2, 2), ("little", 4, 4)),
    "A add9": (("index", 4, 2), ("middle", 2, 2), ("ring", 3, 4)),
    "A 7sus4": (("index", 4, 2), ("ring", 2, 3)),
    "A 9": (("index", 4, 2), ("middle", 2, 2), ("ring", 1, 3), ("little", 3, 4)),
    "B minor": (("index", 5, 2), ("middle", 2, 3), ("ring", 4, 4), ("little", 3, 4)),
    "B minor7": (("index", 5, 2), ("ring", 3, 2), ("little", 1, 2)),
    "B diminished": (("index", 5, 2), ("middle", 4, 3), ("ring", 2, 3), ("little", 3, 4)),
    "C maj7": (("middle", 4, 2), ("ring", 5, 3)),
    "C minor": (("index", 4, 1), ("middle", 2, 1), ("little", 1, 3)),
    "C 6": (("index", 2, 1), ("middle", 4, 2), ("ring", 5, 3), ("little", 3, 2)),
    "D maj7": (("index", 3, 2), ("middle", 2, 2), ("ring", 1, 2)),
    "D minor7": (("index", 2, 1), ("middle", 1, 1), ("ring", 3, 2)),
    "D 6": (("index", 3, 2), ("middle", 1, 2)),
    "D add9": (("index", 3, 2), ("middle", 2, 3), ("ring", 4, 4)),
    "E maj7": (("index", 4, 1), ("middle", 3, 1), ("ring", 5, 2)),
    "E minor7": (("index", 5, 2), ("middle", 4, 2), ("ring", 2, 3)),
    "E 6": (("index", 3, 1), ("middle", 5, 2), ("ring", 4, 2), ("little", 2, 2)),
    "E add9": (("index", 3, 1), ("middle", 5, 2), ("little", 4, 4)),
    "E 7sus4": (("index", 5, 2), ("ring", 3, 2)),
    "F maj7": (("index", 2, 1), ("middle", 3, 2), ("ring", 4, 3)),
    "F minor": (("index", 3, 1), ("middle", 2, 1), ("ring", 4, 3)),
    "G maj7": (("index", 5, 2), ("middle", 6, 3), ("ring", 1, 2)),
    "G minor": (("index", 3, 3), ("middle", 2, 3), ("ring", 1, 3)),
    "G minor7": (("index", 1, 1), ("middle", 3, 3), ("ring", 2, 3), ("little", 4, 5)),
    "G 6": (("index", 5, 2), ("middle", 6, 3)),
}
ALTERNATE_FINGERINGS = (
    ("A major", (("index", 3, 2), ("middle", 4, 2), ("ring", 2, 2))),
    ("C add9", (("index", 4, 2), ("middle", 5, 3), ("ring", 2, 3))),
    ("E minor", (("index", 5, 2), ("middle", 4, 2))),
    ("F major", (("index", 2, 1), ("middle", 3, 2), ("ring", 5, 3), ("little", 4, 3))),
    ("G major", (("index", 5, 2), ("middle", 6, 3), ("ring", 2, 3), ("little", 1, 3))),
)
CHORD_FINGERINGS = (*OPEN_CHORD_SHAPES.items(), *ALTERNATE_FINGERINGS)
MIN_SHAPE_ANCHORS = 2
CHROMATIC_NOTES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")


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
    """Rank shapes and fret offsets using visual location, finger arrangement, and 3D fit."""
    finger_rows = {finger: i for i, finger in enumerate(fingers)}
    target_columns = {target: j for j, target in enumerate(keys)}
    free_cost = SELECTION_SETTINGS["free_cost"]
    robust_free = np.log1p(free_cost)
    # A finger near a string needs more evidence to be left out than one far from the board.
    best_by_finger = np.log1p(scores.min(axis=1))
    idle_costs = robust_free + np.maximum(0, robust_free - best_by_finger)
    guesses = []
    for name, shape in CHORD_FINGERINGS:
        used = {finger for finger, _, _ in shape}
        if not used <= finger_rows.keys():
            continue
        idle_cost = sum(idle_costs[i] for finger, i in finger_rows.items() if finger not in used)
        required_anchors = max(MIN_SHAPE_ANCHORS, len(shape) - 1)
        _, anchor_string, anchor_fret = shape[0]
        for string, fret in keys:
            if string != anchor_string or fret < anchor_fret:
                continue
            offset = fret - anchor_fret
            shifted = [(finger, s, f + offset) for finger, s, f in shape]
            if any((s, f) not in target_columns for _, s, f in shifted):
                continue
            choices = []
            for finger, s, f in shifted:
                i, j = finger_rows[finger], target_columns[s, f]
                choices.append(dict(finger=finger, string=s, fret=f, score=float(scores[i, j]),
                                    image_gap_px=float(pixel_gaps[i, j]), fit_energy=float(fit_energy[i, j])))
            costs = np.array([choice["score"] for choice in choices])
            anchors = int((costs < free_cost).sum())
            # Compare every finger's contribution, including idle fingers and one weak contact.
            cost = float((np.log1p(costs).sum() + idle_cost) / len(fingers))
            root, quality = name.split(" ", 1)
            sounding_root = CHROMATIC_NOTES[(CHROMATIC_NOTES.index(root) + offset) % 12]
            guesses.append(dict(shape=name, fret_offset=offset, chord=f"{sounding_root} {quality}",
                                cost=cost, anchors=anchors, required_anchors=required_anchors, contacts=choices))
    guesses.sort(key=lambda guess: (guess["cost"], guess["fret_offset"], guess["shape"]))
    winner = next((guess for guess in guesses if guess["anchors"] >= guess["required_anchors"]), None)
    if winner is not None:
        def assignment(guess):
            return {(c["finger"], c["string"], c["fret"]) for c in guess["contacts"]}

        chosen = assignment(winner)
        equivalent = sorted({guess["chord"] for guess in guesses
                             if guess["chord"] != winner["chord"] and assignment(guess) == chosen})
        winner = dict(winner, equivalent_chords=equivalent)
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
