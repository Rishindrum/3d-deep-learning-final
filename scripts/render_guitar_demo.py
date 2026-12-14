"""Draw a camera crop and two matched orthographic hand views for each note."""

import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
import numpy as np

INK = "#edf3fa"
MUTED = "#9aadc2"
BACKGROUND = "#08131f"
PANEL = "#101f2e"
AMBER = "#ffc479"
NAVY_BLUE = "#78aee5"
TEAL = "#72e0c2"
LEFTS = (0.042, 0.353, 0.664)
WIDTH = 0.292


def label(fig, x, y, value, *, size=12, color=INK, weight="normal"):
    fig.text(x, y, value, fontsize=size, color=color, weight=weight)


def axis_for(fig, left):
    ax = fig.add_axes([left, 0.225, WIDTH, 0.52])
    ax.set_facecolor(PANEL)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#253a4d")
    return ax


def photo_view(ax, note):
    obs = note["obs"]
    selected = note["fit"].pair
    i, k = selected
    uv = obs.camera.project(obs.hand.points)
    tip = uv[i]
    center = 0.55 * tip + 0.45 * uv.mean(axis=0)
    rgb = note["photo"][..., ::-1]
    height, width = rgb.shape[:2]
    half = min(270, height // 2, width // 2)
    x, y = np.round(
        np.clip(center, [half, half], [width - half, height - half])
    ).astype(int)
    bounds = [x - half, x + half, y + half, y - half]
    ax.imshow(rgb)
    ax.set(xlim=bounds[:2], ylim=bounds[2:])
    axis = obs.obj.axes[k, 0]
    endpoints = (
        obs.obj.centers[k] + np.array([-1, 1])[:, None] * axis * obs.obj.half[k, 0]
    )
    marker = obs.camera.project(endpoints)
    ax.plot(*marker.T, color=AMBER, linewidth=2.2, solid_capstyle="round")
    ax.scatter(*tip, s=47, edgecolor=AMBER, linewidth=1.4, facecolor=PANEL, zorder=3)


def scene(note):
    obs = note["obs"]
    finger, region = note["fit"].pair
    center = obs.obj.centers[region]
    length, width, normal = obs.obj.axes[region]
    view = 1.05 * length + 0.6 * width + 0.45 * normal
    view /= np.linalg.norm(view)
    horizontal = np.cross(normal, view)
    horizontal /= np.linalg.norm(horizontal)
    vertical = np.cross(view, horizontal)
    basis = np.stack([horizontal, vertical, view], axis=1)

    def transform(xyz):
        return (xyz - center) @ basis

    same_scale = [
        transform(v)[:, :2] for v in (note["vertices"][0], note["vertices"][-1])
    ]
    reach = np.concatenate(same_scale)
    low, high = reach.min(axis=0) - 10, reach.max(axis=0) + 10
    low = np.minimum(low, [-33, -20])
    high = np.maximum(high, [33, 28])
    span = np.max(high - low)
    middle = (low + high) / 2
    bounds = np.column_stack([middle - span / 2, middle + span / 2])
    return finger, region, transform, bounds


def mesh_view(ax, note, vertices, geometry, color):
    finger, region, project, bounds = geometry
    obs = note["obs"]
    obj = obs.obj
    ax.set(xlim=bounds[0], ylim=bounds[1], aspect="equal", adjustable="box")
    xyz = project(vertices)
    faces = xyz[obs.hand.faces]
    depth = faces[..., 2].mean(axis=1)
    order = np.argsort(depth)
    norms = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    norms /= np.linalg.norm(norms, axis=1, keepdims=True).clip(1e-8)
    light = np.array([-0.32, 0.48, 0.815])
    illumination = 0.5 + 0.5 * np.abs(norms @ light)
    facecolor = np.array(to_rgb(color)) * illumination[:, None]
    ax.add_collection(
        PolyCollection(
            faces[order, :, :2],
            facecolors=facecolor[order],
            edgecolors="face",
            linewidths=0.32,
            zorder=2,
        )
    )
    starts = obj.centers - obj.axes[:, 0] * obj.half[:, :1]
    ends = obj.centers + obj.axes[:, 0] * obj.half[:, :1]
    local = project(np.stack([starts, ends], axis=1))
    for piece in local:
        ax.plot(*piece[:, :2].T, color="#425b72", linewidth=1.2, zorder=1)
    for fret in sorted({f for _, f in obj.labels}):
        edge = project(ends[[f == fret for _, f in obj.labels]])
        ax.plot(*edge[:, :2].T, color="#5a6f83", linewidth=0.8, zorder=1)
    ax.plot(
        *local[region, :, :2].T,
        color=AMBER,
        linewidth=3.5,
        zorder=4,
        solid_capstyle="round",
    )
    tip = vertices[obs.hand.tips[finger]]
    closest = obj.closest(tip[None])[0, region]
    pair = project(np.stack([tip, closest]))[:, :2]
    ax.plot(*pair.T, linestyle=(0, (2, 2)), color=AMBER, linewidth=1.65, zorder=4)
    ax.scatter(
        *pair[0], s=40, edgecolor=AMBER, facecolor=PANEL, linewidth=1.25, zorder=5
    )


def description(readout):
    if readout is None:
        return "No contact candidate"
    finger, (string, fret) = readout
    return f"{finger.title()}  ·  string {string}  ·  fret {fret}"


def render_frame(note, index, count, path, audio):
    fig = plt.figure(figsize=(14.4, 8.1), dpi=100, facecolor=BACKGROUND)
    label(fig, 0.043, 0.935, "Guitar hand reconstruction", size=26, weight="bold")
    label(
        fig,
        0.043,
        0.886,
        f"Original recording stills  /  {note['time']:.1f} s",
        size=12,
        color=MUTED,
    )
    label(fig, 0.895, 0.924, f"{index} / {count}", size=12, color=MUTED)
    fig.add_artist(Rectangle((0.043, 0.851), 0.913, 0.0014, color="#294254"))

    for left, title, color in zip(
        LEFTS,
        ["Source frame", "HaMeR baseline", "Contact-refined"],
        [INK, NAVY_BLUE, TEAL],
        strict=True,
    ):
        label(fig, left, 0.786, title, size=16, weight="bold", color=color)
    photo_view(axis_for(fig, LEFTS[0]), note)
    bounds = scene(note)
    for left, layer, color in zip(LEFTS[1:], (0, 2), (NAVY_BLUE, TEAL), strict=True):
        mesh_view(axis_for(fig, left), note, note["vertices"][layer], bounds, color)
    label(fig, LEFTS[0], 0.171, "Visible note", size=9, color=MUTED)
    label(
        fig,
        LEFTS[0],
        0.135,
        description(note["reference"]) if note["reference"] else "Contact ambiguous",
        size=12,
        weight="bold",
    )
    label(
        fig,
        LEFTS[0],
        0.094,
        "Gold marks the same candidate segment.",
        size=9,
        color=AMBER,
    )
    for left, key in zip(LEFTS[1:], ("hamer", "scaled"), strict=True):
        values = note["methods"][key]
        label(fig, left, 0.171, "Contact read from 3D pose", size=9, color=MUTED)
        label(fig, left, 0.135, description(values["readout"]), size=12, weight="bold")
        gap = values["selected_segment_gap_mm"]
        label(
            fig,
            left,
            0.094,
            f"Gap to estimated segment   {gap:.1f} mm",
            size=9,
            color=AMBER,
        )
    foot = (
        "Shared side view · Same image projection · Audio synthesized from the refined prediction"
        if audio
        else ("Shared side view · Same image projection")
    )
    label(fig, 0.043, 0.035, foot, size=9, color=MUTED)
    fig.savefig(path, facecolor=BACKGROUND)
    plt.close(fig)
