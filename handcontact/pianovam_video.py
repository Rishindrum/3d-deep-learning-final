"""Sample narrow RGB strips around piano keys at verified source timestamps."""

import re
import subprocess
import tempfile

import cv2
import numpy as np

from .pianovam_data import BLACK, DATASET, FPS, HOST, KEY_X, REVISION, STEP, keyboard_transform

# Black key edges in the video extend beyond the approximate landmark target.
FRONT = np.where(BLACK, 0.645, 1.0)
HEIGHT, WIDTH = 320, 960
FORMAT = 1


def grid(record):
    """Project strips across the front and both sides back to source pixels."""
    x = KEY_X[:, None, None]
    depth = FRONT[:, None, None]
    top = int(record["Point_LT"].split(",")[1]) // 2 * 2 - 48
    half = np.where(BLACK, 0.3, 0.5)[:, None, None]
    # 17 samples along the depth axis, 5 across the front and 3 per side.
    u = np.array([-0.16, -0.08, 0, 0.08, 0.16])
    sides = np.array([-0.08, 0, 0.08])
    xx = np.concatenate([x + u, x - half + sides, x + half + sides], axis=2)
    yy = np.arange(-8, 9)[:, None] * 0.01 + depth
    xy = np.stack(np.broadcast_arrays(xx, yy - np.r_[np.zeros(5), np.full(6, 0.15)]), axis=-1)
    source = cv2.perspectiveTransform(
        xy.reshape(88, -1, 2).astype("f"), np.linalg.inv(keyboard_transform(record))
    )
    source[..., 0] = (source[..., 0] - 0.5) / 2
    source[..., 1] -= top
    if (source < 0).any() or (source >= [WIDTH - 1, HEIGHT - 1]).any():
        raise ValueError("Key outside video crop")
    return top, source


def measure(rgb, source):
    """Return compact byte features for each key, including an edge visibility proxy."""
    pixels = cv2.remap(rgb, source, None, cv2.INTER_LINEAR).reshape(88, 17, 11, 3)
    light = cv2.cvtColor(pixels.reshape(88, -1, 3), cv2.COLOR_RGB2GRAY).reshape(88, 17, 11)
    profile = light[:, :, :5].mean(2)
    diff = (profile[:, 2:] - profile[:, :-2]) * np.where(BLACK, 1, -1)[:, None]
    peak = diff.argmax(1)
    contrast = diff.max(1)
    # Retain subpixel motion even when the edge shifts by less than one sample.
    weights = np.maximum(diff - 10, 0)
    location = (weights @ np.arange(15)) / weights.sum(1).clip(1)
    red = pixels[:, :, :5, 0].mean((1, 2))
    blue = pixels[:, :, :5, 2].mean((1, 2))
    return (
        np.column_stack(
            [
                contrast,
                location * 16,
                profile.mean(1),
                red - blue + 128,
                light[:, :, 5:8].mean((1, 2)),
                light[:, :, 8:].mean((1, 2)),
                light[:, :, 5:8].min(2).mean(1),
                light[:, :, 8:].min(2).mean(1),
                peak * 16,
            ]
        )
        .round()
        .clip(0, 255)
        .astype("uint8")
    )


def check_times(log, first, count):
    pts = np.array(
        [
            float(t)
            for t in re.findall(r"\bn:\s*\d+\s+pts:\s*-?\d+\s+pts_time:([\d.e+-]+)", log)[:count]
        ]
    )
    if len(pts) != count or not np.allclose(
        pts * FPS, np.arange(first, first + count), rtol=0, atol=0.05
    ):
        raise ValueError(
            f"Misaligned video clock at {first} ({len(pts)} timestamps, first {pts[:1]})"
        )
    return float(np.abs(pts * FPS - np.arange(first, first + count)).max())


def decode(record, video, mirror=None, audit=None, *, extractor=None, channels=9):
    name = record["record_time"]
    path = f"Video/{name}.mp4"
    url = f"{HOST}/datasets/{DATASET}/resolve/{REVISION}/{path}?download=true"
    first = video.start - int(STEP[-1])
    count = len(video.frames)
    top, source = grid(record)
    args = ["ffmpeg", "-nostdin", "-nostats", "-hide_banner", "-loglevel", "info", "-copyts"]
    if mirror is None:
        args.extend(["-rw_timeout", "30000000"])
    args += [
        "-ss",
        f"{max(0, first - 0.2) / FPS:.8f}",
        "-threads",
        "3",
        "-i",
        url if mirror is None else str(mirror / path),
        "-map",
        "0:v:0",
        "-filter_threads",
        "1",
        "-vf",
        f"crop=1920:{HEIGHT}:0:{top},scale={WIDTH}:{HEIGHT},showinfo,format=rgb24",
        "-vsync",
        "0",
        "-frames:v",
        str(count),
        "-threads",
        "1",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    data = np.empty((count, 88, channels), dtype=np.uint8)
    with (
        tempfile.TemporaryFile() as log,
        subprocess.Popen(args, stdout=subprocess.PIPE, stderr=log) as proc,
    ):
        try:
            for i in range(count):
                raw = proc.stdout.read(HEIGHT * WIDTH * 3)
                if len(raw) != HEIGHT * WIDTH * 3:
                    log.seek(0)
                    raise RuntimeError(
                        f"Truncated {name} at {i}: {log.read().decode(errors='replace')[-500:]}"
                    )
                rgb = np.frombuffer(raw, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)
                data[i] = (
                    measure(rgb, source) if extractor is None else extractor(rgb, source, top, i)
                )
                if audit and i == min(40, count - 1):
                    overlay = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    for k, points in enumerate(source.reshape(88, 17, 11, 2)):
                        center = tuple(np.rint(points[8, 2]).astype(int))
                        cv2.circle(
                            overlay, center, 2, (0, 205, 255) if BLACK[k] else (220, 130, 0), -1
                        )
                    tips = video.frames[i, :, :2]
                    tips = tips[np.isfinite(tips).all(1)]
                    if len(tips):
                        xy = cv2.perspectiveTransform(
                            tips[None], np.linalg.inv(keyboard_transform(record))
                        )[0]
                        for x, y in xy:
                            cv2.circle(overlay, (round(x / 2), round(y - top)), 4, (20, 0, 255), 1)
                    cv2.imwrite(str(audit), overlay)
            proc.stdout.close()
            if proc.wait(timeout=30):
                raise RuntimeError(f"FFmpeg failed for {name}")
        finally:
            if proc.poll() is None:
                proc.kill()
        log.seek(0)
        error = check_times(log.read().decode(errors="replace"), first, count)
    return data, error


def strips(record, video, out, mirror=None):
    name = record["record_time"]
    path = out / f"{name}.npz"
    signature = [
        REVISION,
        str(FORMAT),
        name,
        str(video.start),
        str(len(video.frames)),
        str(keyboard_transform(record).tolist()),
    ]
    if path.exists():
        with np.load(path) as f:
            if f["signature"].tolist() != signature or f["data"].shape != (
                len(video.frames),
                88,
                9,
            ):
                raise ValueError(f"Incompatible feature cache {path}")
            return f["data"], float(f["error"])
    for attempt in range(3):
        try:
            data, error = decode(record, video, mirror, out / f"{name}.jpg")
            break
        except RuntimeError:
            if attempt == 2:
                raise
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, data=data, error=error, signature=signature)
    tmp.replace(path)
    return data, error
