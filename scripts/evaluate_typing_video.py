"""Run the frozen typing event detector and depth correction on camera estimates."""

import argparse
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch
from scipy.interpolate import interp1d

from handcontact import typing_pose as pose
from handcontact.adapters import ROOT, read
from handcontact.io import save
from scripts.run_typing_pose import METHOD, train_detector
from typing_motion.data import LAYOUT, layout
from typing_motion.metrics import evaluate, ranked, supported
from typing_motion.model import Observation, Plane, Tracks, predict


def scale_to_marker_height(start, camera_center, heights):
    """Use one positive scale per hand and frame, preserving its projection."""
    rays = start.xyz - camera_center
    vertical = rays[..., 2]
    usable = start.visible & (np.abs(vertical) > 1e-3)
    ratios = np.divide(
        heights - camera_center[2], vertical, out=np.ones_like(vertical), where=usable
    )
    candidates = np.ma.array(ratios, mask=~usable | (ratios <= 0) | ~np.isfinite(ratios))
    hand_scale = np.ma.median(candidates.reshape(-1, 2, 5), axis=2).filled(1.0)
    scale = np.repeat(hand_scale, 5, axis=1)
    scaled = camera_center + rays * scale[..., None]
    return pose.PoseInput(np.where(start.visible[..., None], scaled, start.xyz), start.visible)


def depth_error_components(start, rays, reference, events):
    """Measure the part of the baseline error that moving on a ray can fix."""
    frame, _, digit = pose.event_indices(events)
    use = (digit >= 0) & (frame >= 0) & (frame < len(start.xyz))
    frame, digit = frame[use], digit[use]
    visible = reference.visible[frame, digit]
    frame, digit = frame[visible], digit[visible]
    directions = rays[frame, digit]
    error = start.xyz[frame, digit] - reference.xyz[frame, digit]
    parallel = np.einsum("ij,ij->i", error, directions)
    perpendicular = np.linalg.norm(error - parallel[:, None] * directions, axis=1)
    return dict(
        events=len(frame),
        parallel_median_mm=float(np.median(np.abs(parallel))),
        perpendicular_median_mm=float(np.median(perpendicular)),
        parallel_over_20_mm=int((np.abs(parallel) > 20).sum()),
    )


def run(data, records, calibration, estimates, output, *, height_audit=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    person = "005307"
    cal = read(calibration)
    sign = np.array(cal["world_axis_sign"])
    model = cal["models"]["joint_fixed_clock"]
    parameters = np.array(model["x"])
    rotation = cv2.Rodrigues(parameters[:3])[0]
    translation = parameters[3:6]
    offset = parameters[8]
    matrix = np.array(model["K"])
    distortion = np.array(model["distortion"])
    keys, _ = layout(data / LAYOUT)
    captures = Observation.read(records / "observations" / f"{person}.npz")
    # Reserve the camera participant for this experiment. The two other
    # existing training subjects supply model and marker-height calibration.
    training = [p for p in read(records / "manifest.json")["splits"]["train"][:3] if p != person]
    dev = [Observation.read(records / "observations" / f"{p}.npz") for p in training]
    plane = Plane.fit(keys, dev[0])
    development = []
    for name, obs in zip(training, dev, strict=True):
        with np.load(records / "references" / f"{name}.npz") as f:
            reference = supported(Tracks(obs, plane), f["events"])
        development.append((obs.time_ms, pose.to_local(obs, plane), reference))
    offsets, spread, detector, cutoff, broad = train_detector(development, plane)

    with np.load(estimates) as f:
        times = f["time"] + offset
        clock = captures.time_ms / 1000
        camera = interp1d(times, f["camera_xyz"], axis=0, bounds_error=False)(clock)
    indices = np.searchsorted(times, clock).clip(1, len(times) - 1)
    valid = (times[indices] - times[indices - 1] <= 0.06) & np.isfinite(camera).all(axis=(1, 2))
    position = ((-translation @ rotation) * sign - plane.origin) @ plane.basis

    def estimate(track, *, plane_features=False):
        world = ((np.nan_to_num(track) - translation) @ rotation) * sign
        obs = Observation(
            captures.time_ms, world, np.broadcast_to(valid[:, None], captures.visible.shape)
        )
        input_pose = pose.to_local(obs, plane)
        if plane_features:
            # The calibrated keyboard determines candidate x and y from the
            # image. Keep the estimator's vertical motion as an event cue.
            ray = input_pose.xyz - position
            vertical = ray[..., 2]
            use = input_pose.visible & (np.abs(vertical) > 1e-3)
            ratio = np.divide(
                offsets - position[2],
                vertical,
                out=np.zeros_like(vertical),
                where=use,
            )
            xy = (position + ray * ratio[..., None])[..., :2]
            event_xyz = input_pose.xyz.copy()
            event_xyz[..., :2] = np.where(use[..., None], xy, event_xyz[..., :2])
            obs = pose.to_observation(
                pose.PoseInput(event_xyz, input_pose.visible), obs.time_ms, plane
            )
        tracks = Tracks(obs, plane)
        start = pose.smooth(input_pose)
        rays = start.xyz - position
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        inferred, _ = predict(tracks, detector)
        rows = ranked(inferred[METHOD])
        corrected = refine_by_hand(start, rays, rows)
        return tracks, input_pose, start, rays, rows, corrected

    def refine_by_hand(start, rays, rows):
        lower = rows[rows[:, 0] >= broad["cutoff"]]
        weights = np.where(lower[:, 0] >= cutoff["cutoff"], 1.0, 0.25)
        corrected = start.xyz.copy()
        for hand in range(2):
            use = lower[:, 3] // 5 == hand
            digits = slice(5 * hand, 5 * hand + 5)
            f = pose.refine(
                start,
                lower[use, 1:],
                plane.centers,
                offsets,
                plane.pitch,
                gated=True,
                event_spread=spread,
                zero_prior=True,
                shared_sigma=12,
                event_weights=weights[use],
                rays=rays,
            )
            corrected[:, digits] = f[:, digits]
        return corrected

    tracks, input_pose, start, rays, rows, corrected = estimate(camera)
    plane_tracks, _, _, _, plane_rows, plane_corrected = estimate(camera, plane_features=True)
    # Development-only metric scale control. This intentionally uses early
    # measured poses and is reported separately from the monocular baseline.
    ref_camera = (captures.xyz_mm * sign) @ rotation.T + translation
    fit = (clock >= 4) & (clock < 19) & valid
    ratio = ref_camera[fit, :, 2] / camera[fit, :, 2]
    ratio[~captures.visible[fit]] = np.nan
    scale = np.nanmedian(ratio.reshape(-1, 2, 5), axis=(0, 2))
    sized_tracks, _, sized_start, _, sized_rows, sized = estimate(
        camera * np.repeat(scale, 5)[None, :, None]
    )

    height_methods = {}
    if height_audit:
        height_samples = np.concatenate(
            [np.where(p.visible, p.xyz[..., 2], np.nan) for _, p, _ in development], axis=0
        )
        typical_heights = np.nanmedian(height_samples, axis=0)
        for name, heights in (
            ("fixed_height_scale", 20.0),
            ("learned_height_scale", typical_heights),
        ):
            scaled = scale_to_marker_height(start, position, heights)
            height_methods[name] = (scaled.xyz, start.xyz)
            # Match the detector outputs before and after scaling to isolate the pose update.
            height_methods[f"{name}_automatic"] = (
                refine_by_hand(scaled, rays, plane_rows),
                scaled.xyz,
            )

    # Read this participant's log only after all automatic pose predictions.
    with np.load(records / "references" / f"{person}.npz") as f:
        events = f["events"]
    window = (clock >= 20) & (clock < 35)
    capture_pose = pose.to_local(captures, plane)
    shared = valid[:, None] & window[:, None] & capture_pose.visible
    reference = pose.PoseInput(capture_pose.xyz, shared)
    ref_events = events[(events[:, 0] >= 20000) & (events[:, 0] < 35000)]

    def activation(track, ranked_rows):
        activation_events = supported(track, ref_events)
        event_rows = ranked_rows[(ranked_rows[:, 1] >= 20000) & (ranked_rows[:, 1] < 35000)]
        return evaluate(
            event_rows,
            activation_events,
            (track.valid & window).sum() / 3600,
            broad["cutoff"],
            50,
        )

    def pixels(xyz):
        global_xyz = xyz @ plane.basis.T + plane.origin
        camera_xyz = (global_xyz * sign) @ rotation.T + translation
        return cv2.projectPoints(
            camera_xyz.reshape(-1, 3), np.zeros(3), np.zeros(3), matrix, distortion
        )[0].reshape(*xyz.shape[:-1], 2)

    oracle = pose.refine(
        start,
        ref_events,
        plane.centers,
        offsets,
        plane.pitch,
        gated=True,
        event_spread=spread,
        zero_prior=True,
        shared_sigma=12,
        rays=rays,
    )
    methods = dict(
        raw=(input_pose.xyz, start.xyz),
        smoothed=(start.xyz, start.xyz),
        automatic=(corrected, start.xyz),
        keyboard_plane_features=(plane_corrected, start.xyz),
        oracle=(oracle, start.xyz),
        calibrated_scale=(sized_start.xyz, sized_start.xyz),
        calibrated_scale_automatic=(sized, sized_start.xyz),
    )
    methods.update(height_methods)
    scores = {}
    for name, (xyz, initial) in methods.items():
        score = pose.evaluate_pose(reference, xyz, initial, ref_events, plane.centers, offsets)
        score.pop("projection_change_max_mm")
        score.pop("active_depth_median_mm")
        score["max_projection_change_px"] = float(
            np.linalg.norm(pixels(xyz) - pixels(initial), axis=2)[shared].max()
        )
        scores[name] = score
    summary = dict(
        participant=person,
        training=training,
        activation=activation(tracks, rows),
        keyboard_plane_activation=activation(plane_tracks, plane_rows),
        scaled_activation=activation(sized_tracks, sized_rows),
        hand_scale=scale.tolist(),
        scores=scores,
    )
    if height_audit:
        summary["height_audit"] = dict(
            fixed_height_mm=20.0,
            learned_heights_mm=typical_heights.tolist(),
            baseline_error=depth_error_components(start, rays, reference, ref_events),
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    save(output, summary)
    for name, score in scores.items():
        print(name, score)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/how_we_type")
    parser.add_argument("--records", type=Path, default=ROOT / "runs/typing_pose/source")
    parser.add_argument(
        "--calibration", type=Path, default=ROOT / "runs/remaining/camera/calibration.json"
    )
    parser.add_argument(
        "--estimates", type=Path, default=ROOT / "runs/remaining/camera/video_pose.npz"
    )
    parser.add_argument(
        "--height-audit",
        action="store_true",
        help="Include the exploratory object-height baselines",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    default_output = "height_audit.json" if args.height_audit else "metrics.json"
    run(
        args.data,
        args.records,
        args.calibration,
        args.estimates,
        args.output or ROOT / "runs/remaining/camera" / default_output,
        height_audit=args.height_audit,
    )
