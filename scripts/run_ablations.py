"""Compare the seven ablations to M1 with frozen calibration."""

import os
import sys
from pathlib import Path

# Each benchmark worker owns one compute thread.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from handcontact.experiment import ABLATIONS, comparisons, run
from handcontact.io import options


if __name__ == "__main__":
    config, out, _ = options(__doc__)
    run(config, out, (*ABLATIONS, "M1"))
    comparisons(config, out)
