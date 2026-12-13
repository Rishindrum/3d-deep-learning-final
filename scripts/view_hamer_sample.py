"""Create an offline, rotatable 3D view from a HaMeR sample folder."""

import argparse
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go


def create_viewer(sample_dir):
    hand = json.loads((sample_dir / "baseline_hand.json").read_text())
    board = json.loads((sample_dir / "fretboard.json").read_text())
    for key in ("sample_id", "coordinate_system"):
        if hand[key] != board[key]:
            raise ValueError(f"Hand and fretboard disagree on {key}")

    vertices = np.array(hand["vertices_mm"])
    faces = np.array(hand["faces"])
    grid_points = {(item["fret"], item["string"]): item["point_mm"]
                   for item in board["fret_wire_points_mm"]}
    frets = sorted({fret for fret, _ in grid_points})
    strings = sorted({string for _, string in grid_points})
    grid = np.array([[grid_points[fret, string] for string in strings] for fret in frets])
    corners = grid[[0, 0, -1, -1], [0, -1, -1, 0]]
    tip_names = list(hand["fingertips"])
    tips = np.array([hand["fingertips"][name]["point_mm"] for name in tip_names])

    def lines(segments, name, color):
        points = [point for segment in segments for point in [*segment.tolist(), [None] * 3]]
        x, y, z = zip(*points)
        return go.Scatter3d(
            x=x, y=y, z=z, mode="lines", name=name,
            line={"color": color, "width": 4}, hoverinfo="skip",
        )

    figure = go.Figure([
        go.Mesh3d(
            x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
            i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
            color="#4ea8de", opacity=0.82, name="HaMeR hand", showlegend=True, hoverinfo="skip",
        ),
        go.Mesh3d(
            x=corners[:, 0], y=corners[:, 1], z=corners[:, 2],
            i=[0, 0], j=[1, 2], k=[2, 3], color="#a67c48", opacity=0.23,
            name="Estimated string plane", showlegend=True, hoverinfo="skip",
        ),
        lines(grid, "Fret wires", "#d29337"),
        lines(grid.transpose(1, 0, 2), "Strings", "#5f6368"),
        go.Scatter3d(
            x=tips[:, 0], y=tips[:, 1], z=tips[:, 2], text=tip_names,
            mode="markers", marker={"size": 5, "color": "#175ca8"}, name="Fingertips",
            hovertemplate="%{text}<br>x %{x:.1f} mm<br>y %{y:.1f} mm<br>z %{z:.1f} mm<extra></extra>",
        ),
    ])
    figure.update_layout(
        title={"text": f"{hand['sample_id']} · HaMeR hand and fretboard", "x": 0.03},
        template="plotly_white",
        margin={"l": 12, "r": 12, "t": 72, "b": 58},
        legend={"orientation": "h", "y": -0.04},
        scene={
            "xaxis_title": "X · mm",
            "yaxis_title": "Y · mm",
            "zaxis_title": "Depth · mm",
            "aspectmode": "data",
            "dragmode": "orbit",
            "camera": {"eye": {"x": 0.65, "y": -0.45, "z": -1.65},
                       "up": {"x": 0, "y": -1, "z": 0}},
        },
        annotations=[{
            "xref": "paper", "yref": "paper", "x": 0.02, "y": 1.02, "showarrow": False,
            "text": "Drag to rotate · Scroll to zoom · Click legend items to hide or show",
        }],
    )
    destination = sample_dir / "combined_viewer.html"
    figure.write_html(
        str(destination), include_plotlyjs=True, default_height="96vh",
        config={"responsive": True, "scrollZoom": True, "displaylogo": False},
    )
    print(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample_dir", type=Path, nargs="?", default=Path("outputs/hamer/01_Pilot_index"))
    create_viewer(parser.parse_args().sample_dir)
