"""Score held-out geometry only after prediction. Failed fits count as incorrect."""

import numpy as np


def strain(hand, vertices):
    a, b = hand.faces.ravel(), np.roll(hand.faces, 1, axis=1).ravel()
    initial = np.linalg.norm(hand.vertices[a] - hand.vertices[b], axis=1)
    final = np.linalg.norm(vertices[a] - vertices[b], axis=1)
    change = np.abs(final / initial.clip(1e-8) - 1)
    return dict(mean_strain=float(change.mean()), max_strain=float(change.max()))


def score(obs, pred, clean, obj, truth):
    expected = (truth["finger"], truth["region"])
    vertices = pred.vertices
    tips = obs.hand.tips
    error = np.linalg.norm(vertices - clean, axis=1)
    sdf = obj.signed_distance(vertices)
    penetration = float(np.maximum(-sdf, 0).max()) if sdf is not None else None
    uv = obs.camera.project(vertices[tips])
    pixel = np.linalg.norm(uv - obs.pixels, axis=1)
    active = expected[0] >= 0
    row = dict(
        predicted=list(pred.event.key),
        position_mm=pred.event.position,
        correct=pred.event.key == expected,
        detected=pred.event.active,
        tip_mm=float(error[tips].mean()),
        hand_mm=float(error.mean()),
        penetration_mm=penetration,
        active_mm=float(error[tips[expected[0]]]) if active else None,
        reprojection_px=float(pixel[obs.visible].mean()) if obs.visible.any() else None,
        **strain(obs.hand, vertices),
        **pred.diagnostics,
    )
    if pred.alternatives:
        top = [(p["finger"], p["region"]) for p in pred.alternatives[:3]]
        row.update(top3=expected in top, alternatives=pred.alternatives)
    return row


def aggregate(rows):
    positive = [r for r in rows if r["active"]]
    negative = [r for r in rows if not r["active"]]
    good = [r for r in rows if "error" not in r]
    tp = sum(r.get("detected", False) for r in positive)
    fp = sum(r.get("detected", False) for r in negative)
    result = dict(
        n=len(rows),
        failures=len(rows) - len(good),
        contacts=len(positive),
        correct=sum(r.get("correct", False) for r in positive),
        accuracy=sum(r.get("correct", False) for r in positive) / len(positive)
        if positive
        else None,
        overall=sum(r.get("correct", False) for r in rows) / len(rows),
        f1=2 * tp / (tp + fp + len(positive)) if tp + fp + len(positive) else None,
        hover_fp=fp / len(negative) if negative else None,
    )
    for key in (
        "tip_mm",
        "hand_mm",
        "active_mm",
        "penetration_mm",
        "reprojection_px",
        "max_strain",
        "mean_strain",
        "runtime_ms",
        "oracle_correct",
        "top3",
        "margin",
    ):
        values = [r[key] for r in good if r.get(key) is not None]
        if values:
            result[key] = float(
                np.mean(values) if key in ("oracle_correct", "top3") else np.median(values)
            )
    confident = [r for r in good if "confidence" in r]
    if confident:
        p = np.array([r["confidence"] for r in confident])
        y = np.array([r["correct"] for r in confident])
        bins = np.minimum((p * 10).astype(int), 9)
        result["ece"] = sum(abs(float((y - p)[bins == i].sum())) for i in range(10)) / len(y)
        result["high_confidence_accuracy"] = float(y[p >= 0.8].mean()) if (p >= 0.8).any() else None
        result["coverage_at_80"] = float((p >= 0.8).mean())
        result["bounds_fraction"] = np.mean([r["bounds"] for r in confident], axis=0).tolist()
    result["oracle_n"] = sum("oracle_correct" in r for r in good)
    result["oracle_failures"] = sum("oracle_error" in r for r in good)
    return result


def summarize(rows):
    report = {"all": aggregate(rows)}
    for field in ("family", "severity", "active", "ambiguous", "occluded"):
        for value in sorted({r[field] for r in rows}):
            report[f"{field}={value}"] = aggregate([r for r in rows if r[field] == value])
    return report


def paired(reference, candidate, config):
    """Cluster bootstrap on clean scenes. Pair pose metrics on mutual successes."""
    lookup = {r["id"]: r for r in reference}
    pairs = [(lookup[r["id"]], r) for r in candidate if r["id"] in lookup]
    rng = np.random.default_rng(config["seed"])
    result = {}
    for name in ("accuracy", "tip_mm", "hand_mm"):
        groups = {}
        for a, b in pairs:
            if name == "accuracy":
                if not a["active"]:
                    continue
                values = [float(r.get("correct", False)) for r in (a, b)]
            else:
                if "error" in a or "error" in b:
                    continue
                values = [a[name], b[name]]
            groups.setdefault(a["group"], []).append(values)
        if not groups:
            continue
        data = list(groups.values())
        statistic = np.mean if name == "accuracy" else np.median
        matrix = np.concatenate(data)
        # Replicates may be missing when one method fails.
        padded = np.full((len(data), max(map(len, data)), 2), np.nan)
        for i, g in enumerate(data):
            padded[i, : len(g)] = g
        estimates = []
        for batch in range(0, config["bootstrap"], 50):
            n = min(config["bootstrap"] - batch, 50)
            idx = rng.integers(len(data), size=(n, len(data)))
            sampled = padded[idx].reshape(n, -1, 2)
            fn = np.nanmean if name == "accuracy" else np.nanmedian
            estimates.extend(np.diff(fn(sampled, axis=1), axis=1).ravel())
        result[name] = dict(
            n=len(matrix),
            groups=len(groups),
            delta=float(np.diff(statistic(matrix, axis=0))[0]),
            ci95=np.percentile(estimates, [2.5, 97.5]).tolist(),
        )
    return result
