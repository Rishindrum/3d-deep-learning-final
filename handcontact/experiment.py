"""Benchmark driver. Validation selects rejection and temperature, never test labels."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from time import perf_counter

import numpy as np
from scipy.special import logsumexp

from .baselines import nearest, original
from .evaluation import paired, score, summarize
from .io import ROOT, dataset, digest, metadata, read, rows, save
from .optimization import ABLATIONS, Settings, fit, select
from .synthetic import ground_truth, observe

METHODS = ("B0", "B1", "B2", "B3", "B4", "M1")


def calibration_case(pair, settings):
    row, truth = pair
    obs = observe(row)
    keys, energy, _, _ = fit(obs, settings)
    true_key = (truth["finger"], truth["region"])
    match = np.flatnonzero((keys == true_key).all(1))
    return (
        row["family"],
        true_key[0] >= 0,
        nearest(obs, "B0").diagnostics["gap"],
        energy,
        int(match[0]) if len(match) else None,
    )


def calibrate(cases):
    # Maximize balanced detection accuracy (the development set is 75% contact).
    active = np.array([r[1] for r in cases])
    gaps = np.array([r[2] for r in cases])
    advantages = np.array([e[:-1].min() - e[-1] for _, _, _, e, _ in cases])

    def threshold(values, grid):
        def balanced(t):
            return (values[active] <= t).mean() + (values[~active] > t).mean()

        return float(max(grid, key=balanced))

    cutoff = threshold(gaps, range(1, 101))
    prior = threshold(advantages, np.arange(0, 8.01, 0.05))

    def nll(temp):
        loss = []
        for _, _, _, energy, match in cases:
            if match is None:
                continue
            logits = -energy.copy()
            logits[-1] -= prior
            loss.append(logsumexp(logits / temp) - logits[match] / temp)
        return float(np.mean(loss))

    temp = min([0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0], key=nll)
    return dict(
        cutoff=cutoff,
        prior=prior,
        temperature=temp,
        dev_n=len(cases),
        candidate_misses=sum(x[-1] is None for x in cases),
    )


def predict(obs, method, params, settings):
    if method == "B4":
        return original(obs), None
    if method.startswith("B"):
        return nearest(obs, method, cutoff=params["cutoff"]), None
    fitted = fit(obs, settings, method)
    return select(obs, fitted, params["prior"], params["temperature"], method), fitted


def oracle(obs, method, params, fitted, finger, pred):
    if method == "B4":
        if obs.hand.names[finger] == "thumb":
            return None
        return pred if pred.event.finger == finger else original(obs, finger=finger)
    if method.startswith("B"):
        return nearest(obs, method, finger)
    if method == "single":
        return None
    return select(obs, fitted, params["prior"], params["temperature"], method, finger)


def evaluate(pair, method, params, settings):
    row, truth = pair
    obs = observe(row)
    clean, obj = ground_truth(row, truth)
    d = np.sort(obs.obj.distances(obs.hand.points).ravel())
    noise = truth["noise"]
    severe = noise["tip_mm"] >= 10 or abs(noise["depth_mm"]) >= 20
    base = dict(
        id=row["id"],
        family=row["family"],
        group=truth["group"],
        severity="high" if severe else "low",
        active=truth["finger"] >= 0,
        ambiguous=bool(d[1] - d[0] < 3),
        occluded=truth["occluded"],
    )
    started = perf_counter()
    try:
        pred, fitted = predict(obs, method, params, settings)
        elapsed = (perf_counter() - started) * 1000
        result = score(obs, pred, clean, obj, truth)
    except (RuntimeError, ValueError, FloatingPointError) as exc:
        return dict(base, error=str(exc), runtime_ms=(perf_counter() - started) * 1000)
    if base["active"]:
        try:
            known = oracle(obs, method, params, fitted, truth["finger"], pred)
            if known is not None:
                result["oracle_correct"] = known.event.region == truth["region"]
        except (RuntimeError, ValueError, FloatingPointError) as exc:
            result["oracle_error"] = str(exc)
    return dict(base, **result, runtime_ms=elapsed)


def run(config, out, methods):
    pairs = dataset(config, out)
    meta = metadata(config)
    key = digest(
        [
            ROOT / "handcontact" / f"{k}.py"
            for k in (
                "baselines",
                "optimization",
                "evaluation",
                "experiment",
                "geometry",
                "synthetic",
                "adapters",
            )
        ]
        + [ROOT / "scripts" / f"{k}.py" for k in ("refine_contact", "contact_geometry")],
        [config, read(out / "dataset.json")["input_sha256"]],
    )
    settings = Settings(steps=config["steps"])
    calibration_path = out / "calibration.json"
    summary = {}
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        if calibration_path.exists() and read(calibration_path)["key"] == key:
            params = read(calibration_path)
        else:
            dev = [pair for pair in pairs if pair[1]["split"] == "dev"]
            cases = list(pool.map(partial(calibration_case, settings=settings), dev, chunksize=5))
            params = dict(
                key=key,
                mixed=calibrate(cases),
                guitar=calibrate([c for c in cases if c[0] == "guitar"]),
            )
            save(calibration_path, params)
        print("Development calibration", params, flush=True)
        for name in methods:
            method = name.split("-")[0]
            held = name.endswith("-transfer")
            split = "guitar" if held else "mixed"
            test = [
                (a, b)
                for a, b in pairs
                if b["split"] == "test"
                and (not held or a["family"] != "guitar")
                and (method != "B4" or a["family"] == "guitar")
            ]
            start = perf_counter()
            results = []
            worker = partial(evaluate, method=method, params=params[split], settings=settings)
            # A checkpoint contains one complete chunk, never a partially written JSON line.
            for i in range(0, len(test), 400):
                checkpoint = out / f"{name}-{key[:12]}-{i}.jsonl.gz"
                if not checkpoint.exists():
                    chunk = list(pool.map(worker, test[i : i + 400], chunksize=4))
                    save(checkpoint, chunk)
                results.extend(rows(checkpoint))
                print(name, len(results), "/", len(test), flush=True)
            if [r["id"] for r in results] != [a["id"] for a, b in test]:
                raise ValueError("Invalid checkpoint length")
            report = summarize(results)
            summary[name] = report["all"]
            path = out / f"{name}.json"
            if not path.exists() or read(path)["key"] != key:
                save(
                    path,
                    dict(
                        meta,
                        method=name,
                        parameters=params[split],
                        key=key,
                        elapsed_s=perf_counter() - start,
                        report=report,
                    ),
                )
            print(name, report["all"], flush=True)
    return summary


def predictions(out, name):
    meta = read(out / f"{name}.json")
    for offset in range(0, meta["report"]["all"]["n"], 400):
        yield from rows(out / f"{name}-{meta['key'][:12]}-{offset}.jsonl.gz")


def comparisons(config, out):
    if not (out / "M1.json").exists():
        return
    key = read(out / "M1.json")["key"]
    m1 = list(predictions(out, "M1"))
    report = {}
    for name in (*METHODS[:-1], *ABLATIONS, "M1-transfer", "B2-transfer"):
        path = out / f"{name}.json"
        if not path.exists() or read(path)["key"] != key:
            continue
        other = list(predictions(out, name))
        report[name] = paired(other, m1, config)
    if "forced" in report and "B1" in report:
        baseline = list(predictions(out, "B1"))
        forced = list(predictions(out, "forced"))
        report["forced_minus_B1"] = paired(baseline, forced, config)
        report["high_M1_minus_B1"] = paired(
            baseline, [r for r in m1 if r["severity"] == "high"], config
        )
    if "M1-transfer" in report and "B1" in report:
        report["transfer_minus_B1"] = paired(
            list(predictions(out, "B1")), list(predictions(out, "M1-transfer")), config
        )
    save(out / "paired.json", report)
