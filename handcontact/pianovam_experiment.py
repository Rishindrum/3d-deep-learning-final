"""Compare spatial and temporal press evidence on the same candidate set."""

import json
from importlib.metadata import version

import numpy as np
import torch
from torch import nn

from .pianovam_data import (
    CENTER,
    FPS,
    REVISION,
    STEP,
    Clip,
    candidates,
    clip,
    features,
    fetch,
    split_records,
    targets,
)
from .pianovam_metrics import assignments, curves, match_events, peaks, report

MODES = ("single_frame", "window_mean", "ordered_window")
SEED = 5372


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def prepare(out, local=None):
    """Cache compact feature-independent tracks and references for repeatable runs."""
    manifest = out / "manifest.json"
    if manifest.exists():
        data = json.loads(manifest.read_text())
        if data["revision"] != REVISION:
            raise ValueError("Use an output folder for this PianoVAM revision")
        return data
    index = fetch(local=local)
    metadata = json.loads(fetch("metadata.json", local))
    records = split_records(index, metadata)
    entries = []
    for record in records:
        name = record["record_time"]
        if record["group"] != "excluded":
            path = out / f"{name}.npz"
            if not path.exists():
                c = clip(record, local)
                tmp = path.with_suffix(".part")
                with tmp.open("wb") as f:
                    np.savez_compressed(
                        f, frames=c.frames, start=c.start, midi=c.midi, labels=c.labels
                    )
                tmp.replace(path)
            print("Prepared", name, record["group"], flush=True)
        entries.append(dict(id=name, split=record["group"], published_split=record["split"]))
    data = dict(
        revision=REVISION,
        fps=FPS,
        records=entries,
        window_offsets=STEP.tolist(),
        seed=SEED,
        landmark_handedness="swap_raw_streams",
        reference_handedness="anatomical",
    )
    save_json(manifest, data)
    return data


def load_clip(path):
    with np.load(path) as data:
        # The raw MediaPipe labels follow its mirrored-image convention.
        # The overhead clips are unmirrored and the reference labels are anatomical.
        frames = data["frames"][:, [5, 6, 7, 8, 9, 0, 1, 2, 3, 4]]
        return Clip(frames, int(data["start"]), data["midi"], data["labels"])


def model_input(window, static, mode):
    if mode == "single_frame":
        window = np.repeat(window[:, CENTER : CENTER + 1], len(STEP), axis=1)
    elif mode == "window_mean":
        window = np.repeat(window.mean(1, keepdims=True), len(STEP), axis=1)
    return np.concatenate((window.reshape(len(static), -1), static), axis=1).astype(
        np.float32, copy=False
    )


def training_data(videos):
    rng = np.random.default_rng(SEED)
    ws, ss, ys = [], [], []
    for video in videos.values():
        frame, digit, key = candidates(video)
        target, known = targets(video, frame, digit, key)
        positives = np.flatnonzero(target)
        negatives = np.flatnonzero(known & ~target)
        sample = rng.choice(
            negatives, min(len(negatives), max(1, len(positives) * 24)), replace=False
        )
        take = np.r_[positives, sample]
        window, static, _ = features(video, frame[take], digit[take], key[take])
        ws.append(window)
        ss.append(static)
        ys.append(target[take])
    return np.concatenate(ws), np.concatenate(ss), np.concatenate(ys)


def learn(training, mode):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    inputs, static, labels = training
    x = model_input(inputs, static, mode)
    mean = x.mean(0)
    scale = x.std(0).clip(0.05)
    x = torch.from_numpy((x - mean) / scale)
    y = torch.from_numpy(labels.astype(np.float32))
    model = nn.Sequential(
        nn.Linear(x.shape[-1], 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(8.0))
    for epoch in range(16):
        for idx in np.array_split(rng.permutation(len(y)), max(1, len(y) // 512)):
            loss = criterion(model(x[idx]).squeeze(-1), y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval(), mean, scale


def predict(videos, mode, learned=None):
    out = {}
    for name, video in videos.items():
        frame, digit, key = candidates(video)
        scores = []
        for start in range(0, len(frame), 16384):
            sl = slice(start, start + 16384)
            window, static, proximity = features(video, frame[sl], digit[sl], key[sl])
            if learned is None:
                scores.append(proximity)
                continue
            model, mean, scale = learned
            x = model_input(window, static, mode)
            with torch.inference_mode():
                scores.append(model(torch.from_numpy((x - mean) / scale)).squeeze(-1).numpy())
        score = np.concatenate(scores)
        out[name] = dict(
            assignment=assignments(video, frame, digit, key, score),
            peaks=peaks(video, frame, digit, key, score),
            midi=video.midi.tolist(),
        )
    return out


def run(out, manifest):
    torch.set_num_threads(1)
    groups = {
        split: {
            r["id"]: load_clip(out / (r["id"] + ".npz"))
            for r in manifest["records"]
            if r["split"] == split
        }
        for split in ("train", "valid", "test")
    }
    training = training_data(groups["train"])
    print(
        "Training examples",
        len(training[-1]),
        "positive labels",
        int(training[-1].sum()),
        flush=True,
    )
    summary = {}
    for mode in ("geometry", *MODES):
        learned = None if mode == "geometry" else learn(training, mode)
        validation = predict(groups["valid"], mode, learned)
        event, total = match_events(validation)
        cutoff, _, _, f1, _ = curves(event, total)
        threshold = float(cutoff[f1.argmax()])
        test = predict(groups["test"], mode, learned)
        metrics = dict(
            threshold=threshold,
            valid=report(validation, threshold),
            test=report(test, threshold),
            recordings={k: report({k: r}, threshold) for k, r in test.items()},
        )
        summary[mode] = metrics
        save_json(out / f"{mode}_predictions.json", test)
        if learned is not None:
            model, mean, scale = learned
            arrays = {name: param.detach().numpy() for name, param in model.state_dict().items()}
            np.savez_compressed(out / f"{mode}_weights.npz", mean=mean, scale=scale, **arrays)
        print(
            mode, {k: round(v, 4) for k, v in metrics["test"].items() if v is not None}, flush=True
        )
    save_json(
        out / "metrics.json",
        dict(
            protocol=manifest,
            packages={
                name: version(name)
                for name in ("numpy", "scipy", "torch", "opencv-python-headless")
            },
            training_examples=len(training[-1]),
            positive_training_examples=int(training[-1].sum()),
            methods=summary,
        ),
    )


def check_development(out, manifest, local):
    """Check temporal gains by leaving out each development performer in turn."""
    torch.set_num_threads(1)
    metadata = json.loads(fetch("metadata.json", local))
    performer = {r["record_time"]: r["P1_name"] for r in metadata.values()}
    videos = {
        r["id"]: load_clip(out / (r["id"] + ".npz"))
        for r in manifest["records"]
        if r["split"] in ("train", "valid")
    }
    first_record = {}
    for name in videos:
        first_record.setdefault(performer[name], name)
    results = []
    for person in sorted(first_record, key=first_record.get):
        train = {name: v for name, v in videos.items() if performer[name] != person}
        held_out = {name: v for name, v in videos.items() if performer[name] == person}
        training = training_data(train)
        ap = {}
        for mode in ("single_frame", "ordered_window"):
            predictions = predict(held_out, mode, learn(training, mode))
            events, total = match_events(predictions)
            ap[mode] = curves(events, total)[-1]
        fold = dict(train=list(train), held_out=list(held_out), ap=ap)
        results.append(fold)
        print(fold, flush=True)
    save_json(out / "development_folds.json", results)
