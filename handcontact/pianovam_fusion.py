"""Development-only nested performer evaluation of local RGB evidence."""

import gzip
import json
from itertools import combinations
from importlib.metadata import version

import numpy as np
import torch

from .pianovam_data import BLACK, FPS, REVISION, STEP, candidates, features, fetch
from .pianovam_experiment import SEED, learn, load_clip, model_input, save_json, training_data
from .pianovam_metrics import curves, match_events, peaks
from .pianovam_video import strips

MODES = ("landmarks", "rgb", "fusion", "neighbor", "lag", "visible")
RECALL = 0.4
EDGE = 50
KEYS = np.arange(88)
# Match front geometry when shifting the visual evidence to a neighboring key.
RIGHT = KEYS.copy()
LEFT = KEYS.copy()
for color in (True, False):
    ids = KEYS[BLACK == color]
    RIGHT[ids] = ids[np.r_[1 : len(ids), len(ids) - 2]]
    LEFT[ids] = ids[np.r_[1, 0 : len(ids) - 1]]


def visual_input(data, t, k):
    """Seven observations in the same window as the landmark model."""
    index = t[:, None] + STEP + STEP[-1]
    a = data[index, k[:, None]].astype("f") / 255
    other = (data[index, LEFT[k, None], 2].astype("f") + data[index, RIGHT[k, None], 2]) / 510
    visible = a[:, :, 0] >= EDGE / 255
    local = a[:, :, 2] - other
    delta = np.diff(a, axis=1, prepend=a[:, :1])
    return np.concatenate([a, delta, visible[..., None], local[..., None]], axis=2), BLACK[
        k, None
    ].astype("f")


def key_training(train, raw):
    rng = np.random.default_rng(SEED)
    rows = []
    for name, video in train.items():
        f, d, k = candidates(video)
        t, k = np.divmod(np.unique((f - video.start) * 88 + k), 88)
        active = np.zeros((len(video.frames), 88), bool)
        # The padding permits positives within a frame of either clip boundary.
        frames, keys = video.midi.T
        active[frames[:, None] - video.start + STEP[-1] + np.arange(-1, 2), keys[:, None]] = True
        labels = active[t + STEP[-1], k]
        pos, neg = np.flatnonzero(labels), np.flatnonzero(~labels)
        use = np.r_[pos, rng.choice(neg, min(len(neg), len(pos) * 24), replace=False)]
        rows.append((*visual_input(raw[name], t[use], k[use]), labels[use]))
    return tuple(np.concatenate(v) for v in zip(*rows, strict=True))


def logits(learned, build, *arrays):
    model, mean, scale = learned
    chunks = []
    with torch.inference_mode():
        for i in range(0, len(arrays[0]), 16384):
            window, static = build(*(a[i : i + 16384] for a in arrays))[:2]
            x = model_input(window, static, "ordered_window")
            chunks.append(model(torch.from_numpy((x - mean) / scale)).squeeze(-1).numpy())
    return np.concatenate(chunks)


def combine(base, video_score, visible):
    # 8:24 effective positive/negative weight. A constant prior is neutral.
    evidence = 0.5 * np.clip(video_score + np.log(3), -4, 4)
    lag = np.zeros_like(evidence)
    lag[FPS // 2 :] = evidence[: -FPS // 2]
    return dict(
        landmarks=base,
        rgb=video_score,
        fusion=base + evidence,
        neighbor=base + evidence[:, RIGHT],
        lag=base + lag,
        visible=base + np.where(visible, evidence, 0),
    )


def candidate_scores(video, hand):
    f, d, k = candidates(video)
    value = (
        features(video, f, d, k)[2]
        if hand is None
        else logits(hand, lambda *a: features(video, *a), f, d, k)
    )
    size = len(video.frames) - 2 * STEP[-1]
    base = np.full((size, 88), -np.inf)
    digit = np.full(base.shape, -1)
    t = f - video.start
    np.maximum.at(base, (t, k), value)
    best = base[t, k] == value
    # Resolve ties in candidate order, as in the landmark benchmark.
    digit[t[best][::-1], k[best][::-1]] = d[best][::-1]
    return base, digit


def visual_scores(data, vision, frame, key):
    return logits(vision, lambda *x: visual_input(data, *x), frame, key)


def infer(video, data, hand, vision, views=None):
    base, digit = candidate_scores(video, hand)
    a, b = np.indices(base.shape)
    score = visual_scores(data, vision, a.ravel(), b.ravel()).reshape(base.shape)
    seen = data[STEP[-1] : -STEP[-1], :, 0] >= EDGE
    scores = combine(base, score, seen)
    i, j = np.where(np.isfinite(base))
    result = {
        mode: peaks(video, i + video.start, digit[i, j], j, x[i, j]) for mode, x in scores.items()
    }
    for mode, (pixels, model) in (views or {}).items():
        logit = visual_scores(pixels, model, i, j)
        fused = base[i, j] + 0.5 * np.clip(logit + np.log(3), -4, 4)
        result[mode] = peaks(video, i + video.start, digit[i, j], j, fused)
    return result


def candidates_audit(video, data):
    t, d, k = candidates(video)
    has = np.zeros((len(data), 88), bool)
    has[t - video.start + STEP[-1], k] = True
    f, p = video.midi.T
    idx = f - video.start + STEP[-1]
    covered = data[idx, p, 0] < EDGE
    available = has[idx[:, None] + np.arange(-3, 4), p[:, None]].any(1)
    exact = set(zip(t, d, k))
    missed = sum(
        not any((t + dt, d, k) in exact for dt in range(-3, 4)) for t, k, d in video.labels
    )
    return dict(
        notes=len(p),
        manual=len(video.labels),
        candidate_misses=int((~available).sum()),
        pair_misses=missed,
        weak_front=int(covered.sum()),
        black=int(BLACK[p].sum()),
    )


def matched(rows):
    events, n = match_events(rows)
    cut, _, recall, _, ap = curves(events, n)
    fp = np.cumsum([e[-1] is None for e in events])[
        np.r_[np.flatnonzero(np.diff([e[0] for e in events])), len(events) - 1]
    ]
    return events, cut, recall, fp, float(ap)


def operating_point(rows):
    _, cut, r, _, _ = matched(rows)
    ok = np.flatnonzero(r >= RECALL)
    return dict(threshold=float(cut[ok[0] if len(ok) else -1]), reachable=bool(len(ok)))


def metrics(rows, clips, raw, point):
    minutes = sum(len(v.frames) - 2 * STEP[-1] for v in clips.values()) / (FPS * 60)
    events, _, r, fp, ap = matched(rows)
    # First score group reaching the target, with interpolation only across ties.
    hit = np.flatnonzero(r >= RECALL)
    at = None
    if len(hit):
        end = hit[0] + 1
        at = float(np.interp(RECALL, np.r_[0, r[:end]], np.r_[0, fp[:end]]) / minutes)
    labels = {(n, t, k, d) for n, v in clips.items() for t, k, d in v.labels}
    refs = {(n, t, k) for n, v in clips.items() for t, k in v.midi}
    chosen = [e for e in events if e[0] >= point["threshold"]]
    correct = {(n, t, k, d) for _, n, _, k, d, t in chosen if t is not None}

    def subset(n, t, k, part):
        if part in ("black", "white"):
            return BLACK[k] == (part == "black")
        return (raw[n][t - clips[n].start + STEP[-1], k, 0] < EDGE) == (part == "weak")

    by = {}
    for part in ("black", "white", "weak", "visible"):
        count = sum(int(subset(*row, part)) for row in refs)
        tp = sum(int(subset(n, t, k, part)) for n, t, k, _ in correct)
        by[part] = dict(total=count, matched=tp, recall=tp / count if count else None)
    return dict(
        **point,
        ap=ap,
        matched_fp_min=at,
        minutes=minutes,
        recall=len(correct) / len(refs),
        precision=len(correct) / max(1, len(chosen)),
        fp_min=(len(chosen) - len(correct)) / minutes,
        joint_recall=len(labels & correct) / len(labels),
        detections=len(chosen),
        subgroups=by,
    )


def export(path, rows):
    with gzip.open(path, "wt") as handle:
        for name, row in rows.items():
            for s, f, k, d in row["peaks"]:
                event = dict(
                    recording_id=name,
                    time_ms=f * 1000 / FPS,
                    hand="LR"[d // 5],
                    digit=d % 5 + 1,
                    target_id=k + 21,
                    score=s,
                )
                handle.write(json.dumps(event) + "\n")


def evaluate(videos, raw, groups, out, *, views=None):
    predictions = {}
    # Each pair of held performers shares a single inner fit. Neither is in training.
    for count in (2, 1):
        for excluded in combinations(range(len(groups)), count):
            held = {n for i in excluded for n in groups[i]}
            train = {n: v for n, v in videos.items() if n not in held}
            hand = learn(training_data(train), "ordered_window")
            vision = learn(key_training(train, raw), "ordered_window")
            controls = {
                mode: learn(key_training(train, data), "ordered_window")
                for mode, data in (views or {}).items()
            }
            results = {}
            for name in sorted(held):
                v = videos[name]
                if views:
                    inputs = {mode: (data[name], controls[mode]) for mode, data in views.items()}
                    results[name] = infer(v, raw[name], hand, vision, inputs)
                else:
                    results[name] = infer(v, raw[name], hand, vision)
            predictions[excluded] = results
            print("Completed held folds", excluded, flush=True)
    folds = []
    for i, names in enumerate(groups):
        clips = {n: videos[n] for n in names}
        fold = dict(held=names, train=[n for n in videos if n not in clips], methods={})
        for mode in (*MODES, *(views or {})):

            def rows(ids, excluded):
                return {
                    n: dict(midi=videos[n].midi.tolist(), peaks=predictions[excluded][n][mode])
                    for n in ids
                }

            inner = {}
            for j, group in enumerate(groups):
                if i != j:
                    inner.update(rows(group, tuple(sorted((i, j)))))
            val = rows(names, (i,))
            point = operating_point(inner)
            result = metrics(val, clips, raw, point)
            fold["methods"][mode] = result
            export(out / f"fold{i + 1}_{mode}.jsonl.gz", val)
        folds.append(fold)
        print(i, {m: round(row["ap"], 4) for m, row in fold["methods"].items()}, flush=True)
    return folds


def summarize(folds):
    """Descriptive paired resampling of performers, conditional on these fits."""
    names = ("ap", "matched_fp_min", "fp_min", "recall", "precision", "joint_recall")
    samples = np.random.default_rng(SEED).integers(0, len(folds), (10000, len(folds)))
    macro = {}
    paired = {}
    for mode in folds[0]["methods"]:
        macro[mode] = {}
        for name in names:
            vals = [fold["methods"][mode][name] for fold in folds]
            macro[mode][name] = None if None in vals else float(np.mean(vals))
            if mode != "fusion" or None in vals:
                continue
            control = [fold["methods"]["landmarks"][name] for fold in folds]
            if None in control:
                continue
            change = np.array(vals) - control
            ci = np.percentile(change[samples].mean(1), [2.5, 97.5])
            paired[name] = dict(
                delta=float(change.mean()), interval=ci.tolist(), by_performer=change.tolist()
            )
    return dict(macro=macro, fusion_minus_landmarks=paired)


def run(tracks, out, mirror=None, *, extract_views=None):
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True, parents=True)
    manifest = json.loads((tracks / "manifest.json").read_text())
    if manifest["revision"] != REVISION or manifest["fps"] != FPS:
        raise ValueError("Incompatible tracks")
    metadata = {r["record_time"]: r for r in json.loads(fetch("metadata.json", mirror)).values()}
    videos = {}
    groups = {}
    raw = {}
    audit = {}
    views = {}
    cache = out / "strips"
    cache.mkdir(exist_ok=True)
    test_people = {
        v["P1_name"]
        for v in metadata.values()
        if v.get("split") == "test" and v["record_time"] in {r["id"] for r in manifest["records"]}
    }
    for r in manifest["records"]:
        if r["split"] not in ("train", "valid"):
            continue
        n = r["id"]
        record = metadata[n]
        if (
            record["split"] not in ("train", "ext-train", "valid")
            or record["P1_name"] in test_people
        ):
            raise ValueError("Test performer in development split")
        groups.setdefault(record["P1_name"], []).append(n)
        v = videos[n] = load_clip(tracks / f"{n}.npz")
        raw[n], error = strips(record, v, cache, mirror)
        audit[n] = dict(**candidates_audit(v, raw[n]), max_pts_error_frames=error)
        if extract_views is not None:
            data, audit[n]["mask"] = extract_views(record, v)
            for mode, value in data.items():
                views.setdefault(mode, {})[n] = value
        print(n, audit[n], flush=True)
    if len(groups) != 5 or len(videos) != 8:
        raise ValueError("Unexpected development split")
    folds = evaluate(videos, raw, list(groups.values()), out, views=views)
    save_json(
        out / "metrics.json",
        dict(
            revision=REVISION,
            seed=SEED,
            groups=list(groups.values()),
            packages={p: version(p) for p in ("numpy", "torch", "opencv-python-headless", "scipy")},
            audit=audit,
            folds=folds,
            summary=summarize(folds),
        ),
    )
