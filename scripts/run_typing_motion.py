"""CLI for the How We Type development experiment."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from typing_motion.experiment import run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="One training person, one epoch, in-sample")
    mode.add_argument("--development", action="store_true", help="18 training, 6 validation, 3 folds")
    parser.add_argument("--download", action="store_true", help="Fetch missing release files from Zenodo")
    args = parser.parse_args()
    run(ROOT / "data/how_we_type", ROOT / "runs/typing" / ("smoke" if args.smoke else "development"),
        args.download, args.smoke)
