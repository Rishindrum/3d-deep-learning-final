"""Run the PianoVAM landmark benchmark using a fixed public dataset revision."""

import argparse
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from handcontact.pianovam_experiment import check_development, prepare, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/pianovam"))
    parser.add_argument(
        "--mirror", type=Path, help="Local mirror with files.json inventory and release paths"
    )
    parser.add_argument(
        "--development-check",
        action="store_true",
        help="Run the leave-one-development-performer-out check",
    )
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    manifest = prepare(args.output, args.mirror)
    if args.development_check:
        check_development(args.output, manifest, args.mirror)
    else:
        run(args.output, manifest)


if __name__ == "__main__":
    main()
