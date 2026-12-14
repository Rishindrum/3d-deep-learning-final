"""Reproduce the selective contact refinement experiment."""

import argparse
import os
import sys
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from handcontact.io import ROOT, read
from selective_refinement.cache import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/selective_refinement.yaml")
    parser.add_argument("--workers", type=int, help="Override concurrent CPU workers")
    parser.add_argument("--smoke", action="store_true", help="Use 40 observations per family")
    parser.add_argument("--prepare-only", action="store_true", help="Cache the shared fits and stop")
    args = parser.parse_args()
    config = read(args.config)
    benchmark = read(ROOT / config["benchmark"])
    output = ROOT / config["output"]
    if args.smoke:
        benchmark["per_family"] = 40
        output = output / "smoke"
    fresh = dict(benchmark, seed=config["fresh_seed"], test_only=True)
    workers = args.workers if args.workers is not None else benchmark["workers"]
    original = prepare(benchmark, output / "original", workers)
    new = prepare(fresh, output / "fresh", workers)
    if not args.prepare_only:
        from selective_refinement.experiment import run

        run(original, new, benchmark, config, output)


if __name__ == "__main__":
    main()
