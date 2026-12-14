"""Reuse each synthetic scene's numerical optimization across all methods."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from time import perf_counter

import numpy as np

from handcontact.io import ROOT, data_digest, digest, rows, save
from handcontact.optimization import Settings, fit
from handcontact.synthetic import generate, observe


def fit_record(row, settings):
    obs = observe(row)
    start = perf_counter()
    try:
        result = fit(obs, settings)
    except (RuntimeError, ValueError, FloatingPointError) as exc:
        return dict(id=row["id"], error=str(exc), fit_ms=(perf_counter() - start) * 1000)
    return dict(id=row["id"], fit=result, fit_ms=(perf_counter() - start) * 1000)


def unpack(record):
    pairs, energy, motion, iterations = record["fit"]
    return np.asarray(pairs), np.asarray(energy), np.asarray(motion), iterations


def prepare(config, output, workers):
    settings = Settings(steps=config["steps"])
    key = digest(
        [ROOT / "handcontact/optimization.py", ROOT / "scripts/refine_contact.py"],
        [data_digest(config), "selective-fit-v1"],
    )
    cache = output / key[:16]
    cache.mkdir(parents=True, exist_ok=True)
    pairs = list(generate(config))
    if config.get("test_only"):
        pairs = [pair for pair in pairs if pair[1]["split"] == "test"]
    worker = partial(fit_record, settings=settings)
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(pairs), 120):
            batch = [row for row, _ in pairs[start : start + 120]]
            path = cache / f"fits-{start:04d}.jsonl.gz"
            chunk = list(rows(path)) if path.exists() else None
            if chunk is None or [r["id"] for r in chunk] != [r["id"] for r in batch]:
                chunk = list(pool.map(worker, batch, chunksize=4))
                save(path, chunk)
            records.extend(chunk)
            print(f"{output.name}: {len(records)}/{len(pairs)} fits", flush=True)
    return list(zip(pairs, records, strict=True))
