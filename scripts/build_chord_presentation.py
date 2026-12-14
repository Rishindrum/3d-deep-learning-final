"""Package the saved guitar comparisons as an offline viewer and slide images."""

import argparse
import base64
import json
import re
from pathlib import Path

import cv2
import numpy as np

from chord_selection import CHORD_FINGERINGS, OPEN_CHORD_SHAPES, guess_chord, position_scores


SECTIONS = (
    ("single", "Automatic single finger", {"inferred"}),
    ("supplied", "Multiple supplied targets", {"supplied"}),
    ("free", "Multiple inferred targets with free fingers", {"automatic_chord"}),
    ("shape", "Chord shape and fret search", {"guessed_chord"}),
)


def collect(roots):
    frames = {}
    examples = {}
    for (mode, title, sources), directories in zip(SECTIONS, roots, strict=True):
        examples[mode] = {}
        paths = sorted(path for root in directories for path in root.glob("*/comparison.html"))
        for path in paths:
            record = json.loads(path.with_name("refined_hand.json").read_text(encoding="utf-8"))
            if record["contact_source"] not in sources:
                continue
            text = path.read_text(encoding="utf-8")
            data = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', text, re.S)[1])
            name = record["sample_id"]
            selection = record.get("contact_selection", {})
            guess = selection.get("chord_guess")
            targets = ", ".join(f"{c['finger']} S{c['string']} F{c['fret']}"
                                for c in record["selected_contacts"])
            caption = targets or "All fingers free"
            if guess:
                fret_offset = selection.get("fret_offset", 0)
                caption = f"{guess} (+{fret_offset})  |  {caption}"
            elif mode == "shape":
                caption = "No supported shape  |  " + caption
            frame = frames.setdefault(name, {})
            frame[mode] = dict(title=title, caption=caption, viewer=data)
            examples[mode][name] = frame[mode]
        if not examples[mode]:
            raise ValueError(f"No {title.lower()} results found in {directories}")
    return frames, examples


def offline_gallery(path, frames, photos):
    jpeg = {}
    for name, photo in photos.items():
        ok, data = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 86])
        if not ok:
            raise ValueError(f"Could not encode {name}")
        jpeg[name] = "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")
    template = Path(__file__).with_name("mesh_comparison.html").read_text(encoding="utf-8")
    payload = json.dumps(dict(frames=frames, images=jpeg, template=template),
                         allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    path.write_text(HTML.replace("__GALLERY_DATA__", payload), encoding="utf-8")


def title(image, heading, caption, x=24, y=42):
    cv2.putText(image, heading, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (29, 48, 44), 2, cv2.LINE_AA)
    cv2.putText(image, caption, (x, y+30), cv2.FONT_HERSHEY_SIMPLEX, 0.57, (58, 72, 68), 1, cv2.LINE_AA)


def crop_window(photo, cases):
    points = np.vstack([case["viewer"][pose]["uv"] for case in cases for pose in ("baseline", "refined")])
    low = np.maximum(np.floor(points.min(0)).astype(int) - 50, 0)
    high = np.minimum(np.ceil(points.max(0)).astype(int) + 50, photo.shape[1::-1])
    return low, high


def overlay(photo, data, pose, window, size):
    uv = np.asarray(data[pose]["uv"])
    (left, top), (right, bottom) = window
    scale = min(size[0]/(right-left), size[1]/(bottom-top))
    width, height = round((right-left)*scale), round((bottom-top)*scale)
    canvas = cv2.resize(photo[top:bottom, left:right], (width, height), interpolation=cv2.INTER_AREA)

    def pixels(points):
        return np.rint((np.asarray(points) - [left, top])*scale).astype(np.int32)

    surface = canvas.copy()
    points = pixels(uv)
    fill = (234, 170, 80) if pose == "baseline" else (116, 207, 153)
    for face in data["faces"]:
        cv2.fillConvexPoly(surface, points[face], fill, cv2.LINE_AA)
    canvas = cv2.addWeighted(surface, .36, canvas, .64, 0)
    grid = dict(zip(map(tuple, data["keys"]), pixels(data["grid"]["uv"]), strict=True))
    colors = ((51, 188, 255), (255, 204, 93), (165, 135, 255), (198, 196, 108))
    for contact, color in zip(data["contacts"], colors):
        choice = contact["choice"]
        string, fret = choice["string"], choice["fret"]
        cv2.line(canvas, grid[string, fret-1], grid[string, fret], color, 3, cv2.LINE_AA)
        tip = points[contact["vertex"]]
        cv2.circle(canvas, tip, 7, (24, 30, 28), 4, cv2.LINE_AA)
        cv2.circle(canvas, tip, 7, color, 2, cv2.LINE_AA)
    tile = np.full((size[1], size[0], 3), (247, 248, 245), np.uint8)
    x, y = (size[0]-width)//2, (size[1]-height)//2
    tile[y:y+height, x:x+width] = canvas
    return tile


def sheets(output, frames, examples, photos):
    varied = np.full((1080, 1920, 3), (247, 248, 245), np.uint8)
    title(varied, "Four ways to refine a guitar hand", "Registered HaMeR on the left and the fitted mesh on the right", y=50)
    names = {"single": "11_String_1_fret_1.png", "supplied": "02_C1.png",
             "free": "07_A1.png", "shape": "07_A1.png"}
    for index, (mode, cases) in enumerate(examples.items()):
        name = names[mode] if names[mode] in cases else next(iter(cases))
        case, photo = cases[name], photos[name]
        window = crop_window(photo, [case])
        x, y = 24+(index % 2)*950, 105+(index//2)*480
        title(varied, case["title"], case["caption"], x, y+25)
        for j, pose in enumerate(("baseline", "refined")):
            col = x+j*466
            label = "Registered HaMeR" if j == 0 else "Refined"
            cv2.putText(varied, label, (col, y+91), cv2.FONT_HERSHEY_SIMPLEX, .53,
                        (58, 72, 68), 1, cv2.LINE_AA)
            varied[y+100:y+435, col:col+450] = overlay(photo, case["viewer"], pose, window, (450, 335))
    if not cv2.imwrite(str(output/"optimizer_modes.png"), varied):
        raise OSError("Could not write the four-method slide image")

    cases = np.full_like(varied, (247, 248, 245))
    title(cases, "How the chord search changes the selected targets",
          "The shape search tests common chords at every offset that fits the registered grid", y=50)
    for row, name in enumerate(("07_A1.png", "09_G1.png")):
        methods = [frames[name][m] for m in ("supplied", "free", "shape")]
        photo = photos[name]
        window = crop_window(photo, methods)
        y = 125+row*458
        short = ("Supplied", "Closest string or free", "Shape and fret search")
        for j, case in enumerate(methods):
            x = 24+j*629
            title(cases, f"{name[3:5]}  |  {short[j]}", case["caption"], x, y)
            cases[y+48:y+407, x:x+610] = overlay(photo, case["viewer"], "refined", window, (610, 359))
    if not cv2.imwrite(str(output/"a_and_g_comparison.png"), cases):
        raise OSError("Could not write the A and G slide image")


def shifted_shape_sheet(output):
    """Show actual selector outputs for exact, synthetic projected fingertips."""
    image = np.full((1080, 1920, 3), (247, 248, 245), np.uint8)
    title(image, "The same fingering can move up the neck",
          f"Controlled test with synthetic fingertip projections  |  {len(CHORD_FINGERINGS)} fingerings searched", y=75)
    fingers = ("index", "middle", "ring", "little")
    keys = [(s, f) for s in range(1, 7) for f in range(1, 9)]
    segments = np.array([[[64*(f-1), 60*s], [64*f, 60*s]] for s, f in keys])
    energy = np.zeros((len(fingers), len(keys)))
    colors = ((30, 122, 211), (178, 110, 31), (136, 85, 156), (86, 139, 55))
    cases = (("E minor", 0), ("E minor", 3), ("B diminished", 3))
    for column, (shape, offset) in enumerate(cases):
        targets = np.full((len(fingers), 2), -500.)
        for finger, string, fret in OPEN_CHORD_SHAPES[shape]:
            targets[fingers.index(finger)] = segments[keys.index((string, fret + offset))].mean(axis=0)
        scores, gaps = position_scores(targets, keys, segments, energy)
        winner, hypotheses = guess_chord(fingers, keys, scores, gaps, energy)
        x, y = 65 + column*630, 310
        if winner is None:
            raise ValueError(f"No supported chord in shifted-shape example {shape} +{offset}")
        title(image, f"{winner['shape']} shape   /   offset +{winner['fret_offset']}",
              f"Predicted chord {winner['chord']}   |   {len(hypotheses)} hypotheses ranked", x, 220)
        for fret in range(9):
            wire = x + fret*64
            cv2.line(image, (wire, y+60), (wire, y+360), (161, 171, 161), 2, cv2.LINE_AA)
            if fret:
                cv2.putText(image, str(fret), (wire-37, y+25), cv2.FONT_HERSHEY_SIMPLEX,
                            .66, (53, 73, 65), 1, cv2.LINE_AA)
        for string in range(1, 7):
            level = y + string*60
            cv2.line(image, (x, level), (x+512, level), (93, 110, 100), 2, cv2.LINE_AA)
            cv2.putText(image, str(string), (x-23, level+5), cv2.FONT_HERSHEY_SIMPLEX,
                        .55, (53, 73, 65), 1, cv2.LINE_AA)
        reference = x + winner["fret_offset"]*64
        cv2.line(image, (reference, y+56), (reference, y+364), (51, 131, 178), 5, cv2.LINE_AA)
        for row, contact in enumerate(winner["contacts"]):
            finger, string, fret = contact["finger"], contact["string"], contact["fret"]
            color = colors[fingers.index(finger)]
            point = (x+64*fret-32, y+60*string)
            cv2.circle(image, point, 12, color, -1, cv2.LINE_AA)
            cv2.circle(image, (x+8, 730+36*row), 7, color, -1, cv2.LINE_AA)
            cv2.putText(image, f"{finger.title()}   /   string {string}, fret {fret}", (x+25, 737+36*row),
                        cv2.FONT_HERSHEY_SIMPLEX, .64, (53, 73, 65), 1, cv2.LINE_AA)
    title(image, "Gold line marks the fret offset", "The offset describes a capo-like shape translation. "
          "The test supplies fingertip positions and guitar geometry.", 65, 965)
    if not cv2.imwrite(str(output/"shifted_chord_shapes.png"), image):
        raise OSError("Could not write the shifted chord slide image")


HTML = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Guitar refinement comparisons</title>
<style>
body{margin:0;background:#f5f7f3;color:#203b35;font:16px system-ui,sans-serif}
header{padding:1.1rem max(1rem,4vw);border-bottom:1px solid #c9d8ce}
h1{margin:0 0 .65rem;font-size:1.65rem} p{margin:.55rem 0 0}
label{margin-right:1rem} select{font:inherit;background:white;color:inherit;padding:.35rem}
iframe{width:100%;height:82vh;border:0} small{color:#36554b}
</style>
<header><h1>Guitar hand refinement</h1>
<label>Method <select id="method"></select></label>
<label>Frame <select id="frame"></select></label>
<p id="targets" role="status"></p>
<p><small>Use Side view for depth, Photo for alignment, and Finger to inspect chord contacts.</small></p></header>
<iframe title="Guitar hand before and after" id="viewer"></iframe>
<script id="gallery-data" type="application/json">__GALLERY_DATA__</script>
<script>
const q=id=>document.getElementById(id);
const {frames, images, template}=JSON.parse(q('gallery-data').textContent);
const modes=new Map(Object.values(frames).flatMap(frame=>Object.entries(frame)).map(([key,value])=>[key,value.title]));
for(const [key,title] of modes)q('method').add(new Option(title,key));
function views() {
  const previous=q('frame').value;
  q('frame').replaceChildren();
  for(const name of Object.keys(frames).sort())if(frames[name][q('method').value])q('frame').add(new Option(name,name));
  if([...q('frame').options].some(option=>option.value===previous))q('frame').value=previous;
  show();
}
function show() {
  const name=q('frame').value;
  const {caption,viewer}=frames[name][q('method').value];
  q('targets').textContent=caption;
  const packet=JSON.stringify({...viewer,image:images[name]}).replaceAll('<','\\u003c');
  q('viewer').srcdoc=template.replace('__MESH_DATA__',()=>packet);
}
q('method').onchange=views;
q('frame').onchange=show;
views();
</script></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-root", type=Path, required=True,
                        help="Saved single-note and supplied-contact comparison folders")
    parser.add_argument("--single-chord-root", type=Path, default=Path("runs/chord-one-contact"),
                        help="Optional one-contact comparisons on the chord frames")
    parser.add_argument("--auto-root", type=Path, default=Path("runs/automatic-chords"))
    parser.add_argument("--shape-root", type=Path, default=Path("runs/chord-shapes-extended"))
    parser.add_argument("--output", type=Path, default=Path("runs/chord-presentation-extended"))
    args = parser.parse_args()
    frames, examples = collect(((args.original_root, args.single_chord_root), (args.original_root,),
                                (args.auto_root,), (args.shape_root,)))
    photos = {name: cv2.imread(str(Path("data/guitar/frames")/name)) for name in frames}
    if any(photo is None for photo in photos.values()):
        raise ValueError("A source frame is missing")
    args.output.mkdir(parents=True, exist_ok=True)
    offline_gallery(args.output/"index.html", frames, photos)
    sheets(args.output, frames, examples, photos)
    shifted_shape_sheet(args.output)
