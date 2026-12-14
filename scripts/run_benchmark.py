"""Run contact baselines and registration refinement."""

import os
import sys
from pathlib import Path

# Each benchmark worker owns one compute thread.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from handcontact.experiment import METHODS, comparisons, run
from handcontact.io import options


if __name__ == "__main__":
    config, out, args = options(__doc__, methods=True)
    names = (*METHODS, "B2-transfer", "M1-transfer")
    selected = names if args.methods == "all" else args.methods.split(",")
    if set(selected) - set(names):
        raise SystemExit(f"Expected a subset of {names}")
    run(config, out, selected)
    comparisons(config, out)
