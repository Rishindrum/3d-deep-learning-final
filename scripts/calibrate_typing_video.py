"""Fit the camera and video clock using static keys and development marker clicks."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import least_squares, minimize_scalar

from handcontact.adapters import ROOT, read
from handcontact.io import save
from typing_motion.data import LAYOUT, layout
from typing_motion.model import Observation


def intrinsics(params):
    focal = params[6]
    matrix = np.array([[focal, 0, 640], [0, focal, 360], [0, 0, 1]])
    return matrix, np.array([params[7], 0, 0, 0.0])


def project(points, params):
    matrix, distortion = intrinsics(params)
    pixels = cv2.projectPoints(points.reshape(-1, 3), params[:3], params[3:6], matrix, distortion)[
        0
    ]
    return pixels.reshape(*points.shape[:-1], 2)


def summary(errors):
    valid = errors[np.isfinite(errors)]
    return dict(
        n=len(valid), median_px=float(np.median(valid)), p95_px=float(np.percentile(valid, 95))
    )


def run(config, records, data, output):
    clicks = read(config)
    observation = Observation.read(records / "observations" / f"{clicks['participant']}.npz")
    sign = np.array(clicks["axis_sign"])
    # Do not interpolate across missing measurements for the calibration.
    xyz = np.where(observation.visible[..., None], observation.xyz_mm * sign, np.nan)
    interpolate = interp1d(observation.time_ms / 1000, xyz[:, clicks["digit_indices"]], axis=0)
    keys, _ = layout(data / LAYOUT)
    key_world = keys[[ord(row["key"].lower()) - ord("a") for row in clicks["keys"]]] * sign
    key_pixels = np.array([row["pixel"] for row in clicks["keys"]])
    key_fit = np.array([row["fit"] for row in clicks["keys"]])
    speed = clicks["fps_numerator"] / clicks["fps_denominator"]
    time = np.array([row["frame"] for row in clicks["frames"]]) / speed
    motion_pixels = np.array(
        [
            [p if p is not None else [np.nan, np.nan] for p in row["pixels"]]
            for row in clicks["frames"]
        ]
    )
    fit = np.array([row["fit"] for row in clicks["frames"]])
    # Fix the eligible mask across the search. A trial cannot lower its cost
    # by shifting a difficult marker into an occluded part of the track.
    bounds = np.linspace(-0.1, 0.8, 226)
    supported = np.isfinite(interpolate(time[:, None] + bounds)).all(axis=(1, 3))
    use = supported & np.isfinite(motion_pixels[..., 0])
    initial = np.array(clicks["initial_camera"])

    def errors(params, lag, rate, t, px):
        return project(interpolate(t * rate + lag), params) - px

    fit_time, fit_pixels = time[fit], motion_pixels[fit]

    def cost(lag):
        e = errors(initial, lag, 1, fit_time, fit_pixels)[use[fit]]
        return np.sum(np.sqrt(1 + (e / 3) ** 2) - 1)

    grid = np.linspace(0.1, 0.5, 81)
    seed = min(grid, key=cost)
    lag = minimize_scalar(cost, bounds=(seed - 0.01, seed + 0.01), method="bounded").x

    def residual(params, *, affine):
        scale = params[9] if affine else 1.0
        motion = errors(params, params[8], scale, fit_time, fit_pixels)[use[fit]]
        static = project(key_world[key_fit], params) - key_pixels[key_fit]
        return np.concatenate([motion.ravel(), static.ravel()])

    radius = np.array([0.2, 0.2, 0.2, 40, 40, 80])
    lower = np.r_[initial[:6] - radius, 500, -0.7, 0.1]
    upper = np.r_[initial[:6] + radius, 1100, 0.1, 0.6]
    fixed = least_squares(
        lambda x: residual(x, affine=False),
        np.r_[initial, lag],
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=2,
    )
    affine = least_squares(
        lambda x: residual(x, affine=True),
        np.r_[fixed.x, 1.0],
        bounds=(np.r_[lower, 0.995], np.r_[upper, 1.005]),
        loss="soft_l1",
        f_scale=2,
    )
    if not fixed.success or not affine.success:
        raise RuntimeError("Camera fit did not converge")

    result = dict(
        source=clicks["source"], video_fps=speed, world_axis_sign=sign.tolist(), models={}
    )
    for name, parameters in (
        ("static_camera", np.r_[initial, lag, 1.0]),
        ("joint_fixed_clock", np.r_[fixed.x, 1.0]),
        ("joint_affine_clock", affine.x),
    ):
        motion_error = np.linalg.norm(
            errors(parameters, *parameters[8:], time, motion_pixels), axis=2
        )
        key_error = np.linalg.norm(project(key_world, parameters) - key_pixels, axis=1)
        matrix, distortion = intrinsics(parameters)
        result["models"][name] = dict(
            x=parameters.tolist(),
            K=matrix.tolist(),
            distortion=distortion.tolist(),
            fit_motion=summary(motion_error[fit]),
            held_motion=summary(motion_error[~fit]),
            fit_static=summary(key_error[key_fit]),
            held_static=summary(key_error[~key_fit]),
            frame_median_px=dict(
                zip(map(str, time.round(4)), np.nanmedian(motion_error, axis=1).tolist())
            ),
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    save(output, result)
    for name, metrics in result["models"].items():
        print(name, metrics["fit_motion"], metrics["held_motion"], metrics["held_static"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/typing_camera_clicks.json")
    parser.add_argument("--records", type=Path, default=ROOT / "runs/typing_pose/source")
    parser.add_argument("--data", type=Path, default=ROOT / "data/how_we_type")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "runs/remaining/camera/calibration.json"
    )
    args = parser.parse_args()
    run(args.config, args.records, args.data, args.output)
