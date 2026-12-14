"""Compare local key video and hand landmarks on the PianoVAM development split."""

import argparse
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from handcontact.pianovam_fusion import run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tracks", type=Path, default=Path("runs/pianovam"), help="Existing PianoVAM track cache"
    )
    parser.add_argument("--output", type=Path, default=Path("runs/pianovam_video"))
    parser.add_argument(
        "--mirror", type=Path, help="Optional local source with metadata.json and Video/"
    )
    args = parser.parse_args()
    if not (args.tracks / "manifest.json").is_file():
        parser.error("Prepare tracks first with scripts/run_pianovam.py --development-check")
    run(args.tracks, args.output, args.mirror)
