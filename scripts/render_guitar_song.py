"""Render a frame-accurate three-panel guitar video and note timeline."""

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from scripts.render_guitar_demo import (
    AMBER,
    BACKGROUND,
    INK,
    LEFTS,
    MUTED,
    NAVY_BLUE,
    PANEL,
    TEAL,
    axis_for,
    description,
    label,
    mesh_view,
    scene,
)


def note_name(midi):
    names = ("C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "B♭", "B")
    return f"{names[midi % 12]}{midi // 12 - 1}"


class SongRenderer:
    width = 1280
    height = 720

    def __init__(self, title, timeline, fixture):
        self.timeline = timeline
        self.events = timeline["notes"]
        self.duration = timeline["frames"] / timeline["fps"]
        self.fig = Figure(figsize=(12.8, 7.2), dpi=100, facecolor=BACKGROUND)
        self.canvas = FigureCanvasAgg(self.fig)
        label(self.fig, 0.043, 0.935, title, size=24, weight="bold")
        label(
            self.fig,
            0.043,
            0.887,
            "Synthetic synchronization test" if fixture else "Source video and audio",
            size=11,
            color=MUTED,
        )
        self.clock = self.fig.text(
            0.955, 0.925, "", ha="right", fontsize=12, color=MUTED
        )
        for left, title, color in zip(
            LEFTS,
            ("Source video", "HaMeR", "Contact-refined"),
            (INK, NAVY_BLUE, TEAL),
            strict=True,
        ):
            label(self.fig, left, 0.784, title, size=15, weight="bold", color=color)
        self.axes = [axis_for(self.fig, left) for left in LEFTS]
        self.captions = [
            self.fig.text(left, 0.17, "", color=INK, fontsize=11, fontweight="bold")
            for left in LEFTS
        ]
        self.comments = [
            self.fig.text(left, 0.132, "", color=MUTED, fontsize=9) for left in LEFTS
        ]
        timeline_ax = self.fig.add_axes((0.043, 0.052, 0.913, 0.038), facecolor=PANEL)
        timeline_ax.set(xlim=(0, self.duration), ylim=(0, 1), yticks=[], xticks=[])
        for spine in timeline_ax.spines.values():
            spine.set_color("#294254")
        if self.events:
            timeline_ax.barh(
                [0.5] * len(self.events),
                [e["end"] - e["start"] for e in self.events],
                left=[e["start"] for e in self.events],
                height=0.82,
                color=["#3e796f", "#317064"] * (len(self.events) // 2 + 1),
            )
        self.cursor = timeline_ax.axvline(0, color=AMBER, linewidth=2)

    @staticmethod
    def blank(ax, message):
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="auto")
        ax.text(
            0.5,
            0.5,
            message,
            transform=ax.transAxes,
            ha="center",
            va="center",
            color=MUTED,
        )

    def draw(self, frame, event_number):
        time = frame["time"]
        self.clock.set_text(f"{time:05.2f} / {self.duration:05.2f} s")
        self.cursor.set_xdata([time, time])
        for ax in self.axes:
            ax.clear()
            ax.set_facecolor(PANEL)
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_color("#253a4d")
        photo = frame["photo"][..., ::-1]
        self.axes[0].imshow(photo, interpolation="bilinear")
        self.axes[0].set(aspect="equal", adjustable="box")

        if event_number is None:
            heard = "No resolved note"
        else:
            heard = f"{note_name(frame['event']['midi'])}  ·  note {event_number + 1} of {len(self.events)}"
        self.captions[0].set_text(heard)
        self.comments[0].set_text("Microphone pitch estimate")

        if "fit" in frame and frame["fit"].pair[0] >= 0:
            board_view = scene(frame)
            for i, (ax, name, color, mesh) in enumerate(
                zip(
                    self.axes[1:],
                    ("hamer", "refined"),
                    (NAVY_BLUE, TEAL),
                    frame["vertices"],
                    strict=True,
                ),
                start=1,
            ):
                mesh_view(ax, frame, mesh, board_view, color)
                if event_number is None:
                    self.captions[i].set_text(
                        "Depth correction idle" if i == 2 else "HaMeR pose"
                    )
                else:
                    self.captions[i].set_text(description(frame["candidate"][name]))
                self.comments[i].set_text(
                    "Common nearest-3D contact readout"
                    if event_number is not None
                    else ""
                )
        else:
            for ax in self.axes[1:]:
                self.blank(ax, "Pose or fretboard estimate unavailable")
            for item in [*self.captions[1:], *self.comments[1:]]:
                item.set_text("")
        self.canvas.draw()
        return bytes(self.canvas.buffer_rgba())
