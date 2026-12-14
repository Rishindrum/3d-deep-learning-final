"""Prepare and render continuous, source-audio guitar pose comparisons."""

import argparse
from bisect import bisect_right
import csv
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from scipy.io import wavfile
from scipy.signal import find_peaks

from handcontact.adapters import guitar_observation, hand_state, read
from handcontact.guitar_scale import refine_note
from handcontact.io import save
from scripts.run_guitar_audio import RATE, estimate_pitch
from scripts.run_guitar_demo import as_contact, near_tip


def execute(args):
    subprocess.run(args, check=True, stdin=subprocess.DEVNULL)


def estimate_events(audio):
    """Find periodic single-note spans and split repeated pitches at fresh attacks."""
    rate, data = wavfile.read(audio)
    if rate != RATE or data.ndim != 1:
        raise ValueError(f"Expected mono audio at {RATE} Hz")
    data = data.astype(float) / 32768
    hop, window = round(0.02 * rate), round(0.08 * rate)
    starts = np.arange(0, len(data) - window + 1, hop)
    if starts.size < 3:
        return []
    samples = np.lib.stride_tricks.sliding_window_view(data, window)[starts]
    rms = np.sqrt(np.mean(samples**2, axis=1))
    min_level = max(0.001, 0.045 * float(np.percentile(rms, 95)))
    pitch = np.full(len(starts), -1, dtype=int)
    for i in np.flatnonzero(rms >= min_level):
        estimate, confidence = estimate_pitch(samples[i])
        if estimate is not None and confidence >= 0.875:
            pitch[i] = round(estimate)
    # Ignore transient pitch errors shorter than 40 ms.
    pitch[1:-1] = np.where(pitch[:-2] == pitch[2:], pitch[:-2], pitch[1:-1])
    envelope = np.sqrt(np.mean(samples[:, :hop] ** 2, axis=1))
    # A new attack can occur while the same pitch is still ringing.
    growth = np.log(np.maximum(envelope[2:], min_level)) - np.log(
        np.maximum(envelope[:-2], min_level)
    )
    attacks = find_peaks(growth, height=np.log(2.3), distance=5)[0] + 1
    attack_times = (starts[attacks] + hop // 2) / rate
    cuts = np.r_[0, np.flatnonzero(np.diff(pitch)) + 1, len(pitch)]
    events = []
    for start, end in zip(cuts[:-1], cuts[1:], strict=True):
        midi = int(pitch[start])
        if midi < 0 or end - start < 3:
            continue
        # A centered window can report periodicity before the actual attack.
        # Snap nearby pitch starts to their attack before splitting repeated notes.
        first = (starts[start] + window // 2) / rate
        stop = min(len(data) / rate, (starts[end - 1] + window // 2 + hop) / rate)
        nearby = attack_times[np.abs(attack_times - first) <= 0.065]
        if nearby.size:
            first = nearby[np.argmin(np.abs(nearby - first))]
        split = attack_times[
            (attack_times >= first + 0.10) & (attack_times <= stop - 0.06)
        ]
        edges = np.r_[first, split, stop]
        events.extend(
            dict(start=float(a), end=float(b), midi=midi)
            for a, b in zip(edges[:-1], edges[1:], strict=True)
            if b - a >= 0.06
        )
    events.sort(key=lambda event: event["start"])
    for current, following in zip(events, events[1:]):
        current["end"] = min(current["end"], following["start"])
    return [event for event in events if event["end"] > event["start"]]


def prepare(video, work, *, fps, start, duration, ffmpeg):
    """Use one FFmpeg timeline for images, playback audio and pitch analysis."""
    video = video.resolve(strict=True)
    frames = work / "frames"
    if frames.exists() and any(frames.iterdir()):
        raise ValueError(
            f"{frames} already contains a frame sequence. Choose a new work directory."
        )
    frames.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-v",
        "error",
        "-nostdin",
        "-y",
        "-ss",
        str(start),
        "-i",
        str(video),
    ]
    length = ["-t", str(duration)] if duration else []
    # Preserve source channels for playback. The analysis stream is mono.
    alignment = "aresample=async=1:first_pts=0"
    execute(
        command
        + [
            "-map",
            "0:v:0",
            "-vf",
            f"fps={fps}:start_time=0",
            *length,
            "-start_number",
            "0",
            "-threads",
            "1",
            str(frames / "%08d.png"),
            "-map",
            "0:a:0",
            "-vn",
            "-af",
            alignment,
            *length,
            "-c:a",
            "pcm_s16le",
            str(work / "source-audio.wav"),
            "-map",
            "0:a:0",
            "-vn",
            "-af",
            alignment,
            *length,
            "-ac",
            "1",
            "-ar",
            str(RATE),
            "-c:a",
            "pcm_s16le",
            str(work / "pitch-audio.wav"),
        ]
    )
    images = sorted(frames.glob("*.png"))
    if not images:
        raise ValueError("No video frames in the requested interval")
    events = estimate_events(work / "pitch-audio.wav")
    with (work / "estimated_notes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ("start", "end", "midi"))
        writer.writeheader()
        writer.writerows(events)
    save(
        work / "timeline.json",
        dict(
            source=str(video),
            start_seconds=start,
            fps=fps,
            frames=len(images),
            notes=events,
        ),
    )
    print(f"{len(images)} video frames and {len(events)} candidate notes in {work}")


def frame_note(image, poses, camera, time, event):
    """Use only this frame's exported pose. A missing pose stays visible as a gap."""
    photo = cv2.imread(str(image))
    if photo is None:
        raise OSError(f"Could not decode {image}")
    entry = dict(photo=photo, time=time, event=event)
    directory = poses / image.stem
    hand_file, board_file = (
        directory / "baseline_hand.json",
        directory / "fretboard.json",
    )
    if not (hand_file.is_file() and board_file.is_file()):
        return entry
    if photo.shape[:2] != (camera["image_height_px"], camera["image_width_px"]):
        raise ValueError(f"Camera calibration dimensions differ from {image.name}")
    record = read(hand_file)
    obs = guitar_observation(
        image.name, record, read(board_file), camera, hand_state(record, weighted=False)
    )
    fit = refine_note(obs, pitch=event["midi"] if event else None)
    vertices = (
        obs.hand.vertices,
        fit.vertices if event else obs.hand.vertices,
    )
    candidate = {
        name: as_contact(obs, near_tip(obs, v))
        for name, v in zip(("hamer", "refined"), vertices, strict=True)
    }
    return dict(entry, obs=obs, fit=fit, vertices=vertices, candidate=candidate)


def render(work, poses, calibration, output, *, ffmpeg, title, fixture=False):
    from scripts.render_guitar_song import SongRenderer

    timeline = read(work / "timeline.json")
    fps, count = timeline["fps"], timeline["frames"]
    events = timeline["notes"]
    starts = [e["start"] for e in events]
    if not events:
        print(
            "The pitch estimator found no eligible notes. Verify the audio before using this comparison."
        )
    camera = read(calibration)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.stem + ".part.mp4")
    renderer = SongRenderer(title, timeline, fixture)
    command = [
        ffmpeg,
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        f"{renderer.width}x{renderer.height}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        "-i",
        str(work / "source-audio.wav"),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-t",
        f"{count / fps:.9f}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        str(temporary),
    ]
    rows = []
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            for frame in range(count):
                time = frame / fps
                k = bisect_right(starts, time) - 1
                event = events[k] if k >= 0 and time < events[k]["end"] else None
                image = work / "frames" / f"{frame:08d}.png"
                note = frame_note(image, poses, camera, time, event)
                process.stdin.write(renderer.draw(note, k if event else None))
                rows.append(
                    dict(
                        frame=frame,
                        start=time,
                        estimated_midi=event["midi"] if event else None,
                        readout=note.get("candidate"),
                        refined=bool(event and "fit" in note),
                    )
                )
            process.stdin.close()
            if process.wait():
                raise OSError("FFmpeg could not encode the comparison")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    save(
        output.with_suffix(".json"),
        dict(
            timeline=timeline,
            frames_with_pose=sum(r["readout"] is not None for r in rows),
            synthetic_fixture=fixture,
            predictions=rows,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    system_ffmpeg = Path("/usr/bin/ffmpeg")
    parser.add_argument(
        "--ffmpeg",
        default=str(system_ffmpeg)
        if system_ffmpeg.is_file()
        else shutil.which("ffmpeg") or "ffmpeg",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    clip = commands.add_parser(
        "prepare", help="Extract timestamp-aligned frames and source audio"
    )
    clip.add_argument("video", type=Path)
    clip.add_argument("work", type=Path)
    clip.add_argument("--fps", type=int, choices=range(1, 61), default=24)
    clip.add_argument("--start", type=float, default=0)
    clip.add_argument("--duration", type=float)
    video = commands.add_parser(
        "render", help="Render matching per-frame pose exports with source audio"
    )
    video.add_argument("work", type=Path)
    video.add_argument("poses", type=Path)
    video.add_argument("calibration", type=Path)
    video.add_argument("output", type=Path)
    video.add_argument("--title", default="Guitar performance")
    video.add_argument(
        "--fixture", action="store_true", help="Label a synthetic synchronization test"
    )
    args = parser.parse_args()
    if args.command == "prepare":
        if args.start < 0 or args.duration is not None and args.duration <= 0:
            parser.error("Start must be nonnegative and duration must be positive")
        prepare(
            args.video,
            args.work,
            fps=args.fps,
            start=args.start,
            duration=args.duration,
            ffmpeg=args.ffmpeg,
        )
    else:
        render(
            args.work,
            args.poses,
            args.calibration,
            args.output,
            ffmpeg=args.ffmpeg,
            title=args.title,
            fixture=args.fixture,
        )


if __name__ == "__main__":
    main()
