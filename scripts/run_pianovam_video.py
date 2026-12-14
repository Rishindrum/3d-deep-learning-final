"""Compare local key video and hand landmarks on the PianoVAM development split."""

import argparse
import os
import sys
from functools import partial
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from handcontact.pianovam_attribution import extract
from handcontact.pianovam_fusion import run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tracks", type=Path, default=Path("runs/pianovam"), help="Existing PianoVAM track cache"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--mirror", type=Path, help="Optional local source with metadata.json and Video/"
    )
    parser.add_argument("--attribute", action="store_true", help="Run RGB hand-mask controls")
    args = parser.parse_args()
    if args.output is None:
        args.output = Path("runs/pianovam_attribution" if args.attribute else "runs/pianovam_video")
    extract_views = None
    if args.attribute:
        cache = args.output / "masks"
        cache.mkdir(parents=True, exist_ok=True)
        extract_views = partial(extract, out=cache, mirror=args.mirror)
    if not (args.tracks / "manifest.json").is_file():
        parser.error("Prepare tracks first with scripts/run_pianovam.py --development-check")
    run(args.tracks, args.output, args.mirror, extract_views=extract_views)
