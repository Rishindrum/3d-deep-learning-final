"""Generate and validate the paired synthetic benchmark."""

import os
import sys
from pathlib import Path

# Each benchmark worker owns one compute thread.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collections import Counter
from time import perf_counter

from handcontact.io import data_digest, metadata, options, save
from handcontact.synthetic import generate


def main():
    config, out, _ = options(__doc__)
    start = perf_counter()
    observations, references = zip(*generate(config))
    counts = Counter(t["split"] for t in references)
    manifest = metadata(config)
    manifest.update(
        input_sha256=data_digest(config),
        count=len(references),
        counts=dict(counts),
        synthetic=True,
        seconds=perf_counter() - start,
    )
    save(out / "observations.jsonl.gz", observations)
    save(out / "references.jsonl.gz", references)
    save(out / "dataset.json", manifest)
    print("Synthetic examples:", counts, "in", out)


if __name__ == "__main__":
    main()
