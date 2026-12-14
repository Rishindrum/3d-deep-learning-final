"""Prepare disjoint, stripped observation and reference files from Zenodo 4047775."""

import csv
import hashlib
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from string import ascii_uppercase
from urllib.parse import quote
from zipfile import ZipFile

import numpy as np
import pandas as pd

RECORD = "https://zenodo.org/api/records/4047775"
MOTION = "Motion Capture.zip"
LOG = "Typing data v2.0.zip"
LAYOUT = "keyboard_flat_coordinates.csv"
PILOT = "005307"
MARKERS = [f"Hands_{h}_{d}4" for h in "LR" for d in "TIMRL"]
AXES = [f"{m}_{a}" for m in MARKERS for a in "xyz"]
FINGERS = [f"{h}_{d}" for h in "LR" for d in ("Thumb", "Index", "Middle", "Ring", "Little")]
FPS = 60


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def fetch(directory, download):
    """Only fetch the four listed files. Never extract the archive."""
    directory.mkdir(exist_ok=True, parents=True)

    def get(path, url):
        if not path.exists() and not download:
            raise FileNotFoundError(f"{path} missing. Run with --download.")
        if not path.exists():
            part = path.with_suffix(path.suffix + ".part")
            subprocess.run(["curl", "-fsSL", "--retry", "3", "-C", "-", url, "-o", str(part)],
                           check=True)
            part.replace(path)

    index = directory / "manifest.json"
    get(index, RECORD)
    files = {r["key"]: r for r in json.loads(index.read_text())["files"]}
    checksums = {}
    for name in ("Readme.txt", LAYOUT, LOG, MOTION):
        path = directory / name
        get(path, f"{RECORD}/files/{quote(name)}/content")
        record = files[name]
        with path.open("rb") as fp:
            digest = "md5:" + hashlib.file_digest(fp, "md5").hexdigest()
        if path.stat().st_size != record["size"] or digest != record["checksum"]:
            raise ValueError(f"Size or checksum mismatch for {name}: {digest}")
        checksums[name] = digest
    return checksums


def uid(value):
    s = str(value).strip()
    if not re.fullmatch(r"[0-9]{1,6}", s):
        raise ValueError(f"Invalid participant ID {s!r}")
    return s.zfill(6)


def split_ids(ids):
    people = sorted(set(map(uid, ids)), key=int)
    if len(people) != 30:
        raise ValueError(f"Expected 30 unique motion IDs, got {len(people)}")
    return dict(train=people[:18], validation=people[18:24], test=people[24:])


def inventory(motion, logs):
    def members(z, suffix):
        out = defaultdict(list)
        for name in sorted(z.namelist()):
            if name.endswith(suffix):
                out[uid(Path(name).name.split("_")[0])].append(name)
        return out

    m, l = members(motion, "_matched.csv"), members(logs, "_matched.txt")
    splits = split_ids(m)
    # This revision contains one session per participant. Do not guess pairings.
    problems = {p: [len(m[p]), len(l[p])] for p in sorted(set(m) | set(l))
                if len(m[p]) != 1 or len(l[p]) != 1}
    return dict(splits=splits, motion=dict(m), logs=dict(l), unmatched_files=problems)


def layout(path):
    df = pd.read_csv(path, sep="\t")
    keys = df.key.str.upper()
    letters = df.loc[keys.isin(list(ascii_uppercase))].copy()
    letters.index = letters.key.str.upper()
    if sorted(letters.index) != list(ascii_uppercase):
        raise ValueError("Expected exactly one physical key per ASCII letter")
    coords = letters.loc[list(ascii_uppercase), list("xyz")].to_numpy() * 1000
    audit = dict(duplicate_symbols=sorted(df.key[df.key.duplicated()].unique()),
                 shared_centers=[list(g.key) for _, g in df.groupby(list("xyz")) if len(g) > 1])
    return coords, audit


def unix_ms(seconds):
    """Both clocks are decimal Unix seconds recorded to millisecond precision."""
    t = np.asarray(seconds, dtype=np.float64)
    if not np.all(np.isfinite(t) & (t > 1e9) & (t < 2e9)):
        raise ValueError("Expected Unix seconds in this release")
    return np.rint(t * 1000).astype(np.int64)


def read_motion(stream):
    for line in stream:
        fields = line.rstrip(b"\r\n").decode("latin1").split("\t")
        if fields[0] == "uid":
            break
    else:
        raise ValueError("No uid header")
    needed = ["time", "key_symbol", *AXES]
    missing = sorted(set(AXES) - set(fields))
    if not set(needed[:2]).issubset(fields) or len(missing) == len(AXES):
        raise ValueError("Missing motion time, key audit column or distal tracks")
    # Do not parse transcriptions, event indices or any other metadata.
    frame = pd.read_csv(stream, names=fields, usecols=[x for x in needed if x in fields],
                        sep="\t", quoting=csv.QUOTE_NONE, encoding="latin1",
                        index_col=False, low_memory=False)
    clock = unix_ms(frame.time)
    if np.any(np.diff(clock) <= 0):
        raise ValueError("Nonmonotone motion times")
    xyz = frame.reindex(columns=AXES).to_numpy(np.float32).reshape(-1, 10, 3) * 1000
    visible = np.isfinite(xyz).all(-1) & np.any(xyz != 0, axis=-1)
    xyz[~visible] = 0
    events = [(int(t), str(s)) for t, s in zip(clock, frame.key_symbol) if pd.notna(s)]
    return clock, xyz, visible, events, missing


def read_log(stream):
    cols = stream.readline().rstrip().decode("latin1").split("\t")
    indices = [cols.index(k) for k in ("input_time", "key_symbol", "finger")]
    rows = []
    for line in stream:
        if line.strip():
            values = line.rstrip(b"\r\n").split(b"\t", max(indices) + 1)
            rows.append(tuple(values[i].decode("latin1") for i in indices))
    t = unix_ms([row[0] for row in rows])
    return [(int(ms), symbol, finger) for ms, (_, symbol, finger) in zip(t, rows)]


def clock_audit(events, log):
    # One-to-one check against the nearest motion frame for the SAME symbol.
    pool = defaultdict(list)
    for t, symbol in events:
        pool[symbol.lower()].append(t)
    offsets = []
    for t, symbol, _ in log:
        times = pool[symbol.lower()]
        if times:
            v = min(times, key=lambda x: (abs(x - t), x))
            if abs(v - t) <= 8:
                offsets.append(v - t)
                times.remove(v)
    return dict(paired=len(offsets), unmatched_motion=len(events)-len(offsets),
                unmatched_log=len(log)-len(offsets),
                median_signed_ms=float(np.median(offsets)) if offsets else None,
                max_abs_ms=max(map(abs, offsets), default=None))


def resample(relative_ms, xyz, visible):
    """Nearest native sample within 4 ms. Preserve missingness and real time gaps."""
    grid = np.arange(int(relative_ms[-1] * FPS // 1000) + 1) * 1000 / FPS
    j = np.searchsorted(relative_ms, grid)
    i = np.maximum(0, j - 1)
    k = np.where(grid - relative_ms[i] <= relative_ms[j] - grid, i, j)
    ok = np.abs(relative_ms[k] - grid) <= 4
    vis = visible[k] & ok[:, None]
    return grid, np.where(vis[..., None], xyz[k], 0), vis


def prepare_record(stream, log_stream, out, name):
    time, xyz, vis, events, missing = read_motion(stream)
    log = read_log(log_stream)
    audit = clock_audit(events, log)
    audit.update(frames=len(time), median_step_ms=float(np.median(np.diff(time))),
                 max_step_ms=int(np.diff(time).max()), gaps_over_8ms=int((np.diff(time) > 8).sum()),
                 missing_axes=missing, missing_frames_per_digit=(~vis).sum(0).tolist(),
                 log_rows=len(log), nonletters=dict(Counter(k for _, k, _ in log
                                                          if k.upper() not in list(ascii_uppercase))))
    # Some embedded annotation streams end before the motion (e.g. 120778).
    # Audit their overlap, while retaining the full independent v2 reference.
    audit["log_after_annotations"] = sum(t > events[-1][0] + 8 for t, _, _ in log) if events else len(log)
    audit["outside_motion"] = sum(not time[0] <= t <= time[-1] for t, _, _ in log)
    if not log or not events or audit["paired"] < .95 * len(events):
        dump(out / f"{name}_clock_issue.json", audit)
        raise ValueError(f"{name}: inspect clock mismatch before continuing")
    grid, positions, visible = resample(time - time[0], xyz, vis)
    np.savez(out / "observations" / f"{name}.npz", time_ms=grid, xyz_mm=positions, visible=visible)
    refs = [(t - int(time[0]), ascii_uppercase.index(key.upper()),
             FINGERS.index(finger) if finger in FINGERS else -1)
            for t, key, finger in log if key.upper() in list(ascii_uppercase)]
    np.savez(out / "references" / f"{name}.npz", events=np.asarray(refs, dtype=np.int64).reshape(-1, 3))
    audit.update(letters=len(refs), missing_finger=sum(d < 0 for _, _, d in refs))
    return audit


def prepare(directory, out, download=False, smoke=False):
    hashes = fetch(directory, download)
    keys, key_audit = layout(directory / LAYOUT)
    out.mkdir(exist_ok=True, parents=True)
    for part in ("observations", "references"):
        (out / part).mkdir(exist_ok=True)
    with ZipFile(directory / MOTION) as motion, ZipFile(directory / LOG) as logs:
        manifest = inventory(motion, logs)
        manifest.update(checksums=hashes, layout=key_audit)
        dump(out / "manifest.json", manifest)
        if manifest["unmatched_files"] or manifest["splits"]["train"][0] != PILOT:
            raise ValueError("Unexpected release inventory, see manifest.json")
        split = manifest["splits"]
        audit = {}
        for p in ([PILOT] if smoke else split["train"] + split["validation"]):
            with motion.open(manifest["motion"][p][0]) as m, logs.open(manifest["logs"][p][0]) as l:
                audit[p] = prepare_record(m, l, out, p)
            print(p, "clock pairs", audit[p]["paired"], "unmatched log",
                  audit[p]["unmatched_log"], flush=True)
            dump(out / "audit.json", audit)
    return keys, split
