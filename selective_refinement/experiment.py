"""Evaluate frozen selective refinement, sharing numerical fits with the baselines."""

from pathlib import Path
from time import perf_counter

import numpy as np
import plotly.graph_objects as go

from handcontact.baselines import nearest
from handcontact.evaluation import paired, score, summarize
from handcontact.experiment import calibrate
from handcontact.io import metadata, save
from handcontact.optimization import select
from handcontact.synthetic import ground_truth, observe

from .cache import unpack
from .calibration import best_point, calibrate_policies
from .decision import evidence, gated_prediction, prediction


METHODS = ("B1", "B2", "M1", "M1_forced", "free", "M1_budget", "M1_matched",
           "rerank_only", "rejection_only", "selective")


def learn(development, config):
    cases, examples = [], []
    for (row, truth), record in development:
        key = (truth["finger"], truth["region"])
        info = None
        if "fit" in record:
            obs = observe(row)
            fitted = unpack(record)
            info = evidence(obs, fitted)
            match = np.flatnonzero((info.pairs == key).all(axis=1))
            cases.append((row["family"], key[0] >= 0, nearest(obs, "B0").diagnostics["gap"],
                          info.energy, int(match[0]) if len(match) else None))
        examples.append(dict(key=key, info=info, family=row["family"], group=truth["group"]))
    legacy = calibrate(cases)
    rejection, selective, m1_curve = calibrate_policies(examples, config)
    matched = max((point for point in m1_curve if point["hover_fp"] <= selective.point["hover_fp"] + 1e-12),
                  key=lambda point: (point["hover_fp"], point["accuracy"], point["threshold"]))
    return dict(legacy=legacy, rejection_only=rejection, selective=selective,
                m1_curve=m1_curve, budget=best_point(m1_curve, config["hover_budget"]),
                matched=matched)


def evaluate(samples, policy):
    results = {method: [] for method in METHODS}
    for (row, truth), record in samples:
        obs = observe(row)
        clean, obj = ground_truth(row, truth)
        key = (truth["finger"], truth["region"])
        n = truth["noise"]
        distances = np.sort(obs.obj.distances(obs.hand.points).ravel())
        base = dict(id=row["id"], family=row["family"], group=truth["group"],
                    severity="high" if n["tip_mm"] >= 10 or abs(n["depth_mm"]) >= 20 else "low",
                    active=key[0] >= 0, ambiguous=bool(distances[1] - distances[0] < 3),
                    occluded=truth["occluded"])
        settings = policy["legacy"]
        fitted = info = None
        info_ms = 0
        if "fit" in record:
            fitted = unpack(record)
            started = perf_counter()
            info = evidence(obs, fitted)
            info_ms = (perf_counter() - started) * 1000
        for method, target in results.items():
            started = perf_counter()
            fit_ms = 0 if method in ("B1", "B2") else record["fit_ms"]
            try:
                if method in ("B1", "B2"):
                    pred = nearest(obs, method, cutoff=settings["cutoff"])
                elif fitted is None:
                    target.append(dict(base, error=record["error"], runtime_ms=fit_ms))
                    continue
                elif method in ("M1", "M1_forced"):
                    pred = select(obs, fitted, settings["prior"], settings["temperature"],
                                  variant="forced" if method == "M1_forced" else "M1")
                elif method == "free":
                    pred = prediction(obs, fitted, info.free)
                else:
                    fit_ms += info_ms
                    weight = policy["selective"].weight if method in ("rerank_only", "selective") else 0
                    if method in ("rejection_only", "selective"):
                        model = policy[method]
                        pred = gated_prediction(obs, fitted, info, model.gate, weight,
                                                model.point["threshold"])
                    else:
                        rank = info.rank(weight)
                        prior = (settings["prior"] if method == "rerank_only"
                                 else -policy["budget" if method == "M1_budget" else "matched"]["threshold"])
                        best_energy = info.energy[info.rank(0)[0]]
                        winner = rank[0] if best_energy <= info.energy[info.free] + prior else info.free
                        pred = prediction(obs, fitted, winner)
                elapsed = fit_ms + (perf_counter() - started) * 1000
                metrics = score(obs, pred, clean, obj, truth)
                d3 = obs.obj.distances(pred.vertices[obs.hand.tips])
                readout = np.unravel_index(d3.argmin(), d3.shape)
                metrics.update(readout=list(map(int, readout)), readout_correct=readout == key,
                               expected=list(key), runtime_ms=elapsed)
                target.append(dict(base, **metrics))
            except (RuntimeError, ValueError, FloatingPointError) as exc:
                target.append(dict(base, error=str(exc), runtime_ms=fit_ms+(perf_counter()-started)*1000))
    return results


def metrics(rows):
    result = summarize(rows)
    for label, values in result.items():
        if label == "all":
            subset = rows
        else:
            field, value = label.split("=", 1)
            subset = [row for row in rows if str(row[field]) == value]
        values["coverage"] = sum(bool(row.get("detected")) for row in subset) / len(subset)
        positive = [row for row in subset if row["active"]]
        good = [row["max_strain"] for row in subset if "max_strain" in row]
        values["edge_strain_p95"] = float(np.percentile(good, 95)) if good else None
        values["readout_accuracy"] = (
            sum(bool(row.get("readout_correct")) for row in positive) / len(positive) if positive else None
        )
    return result


def comparisons(results, config):
    out = {}
    for baseline in ("B1", "B2", "M1_matched", "M1_budget", "M1_forced", "free"):
        left, right = results[baseline], results["selective"]
        scopes = {"all": right, "high": [row for row in right if row["severity"] == "high"]}
        for family in sorted({row["family"] for row in right}):
            scopes[family] = [row for row in right if row["family"] == family]
        out[baseline] = {name: paired(left, rows, config) for name, rows in scopes.items()}
        for name, rows in scopes.items():
            left_by_id = {row["id"]: row for row in left}
            hovers = [row for row in rows if not row["active"]]
            if hovers:
                # Reuse the clean-scene bootstrap's mean-of-indicators path.
                def as_detection(value):
                    return dict(value, active=True, correct=value.get("detected", False))

                out[baseline][name]["hover_fp"] = paired(
                    [as_detection(left_by_id[row["id"]]) for row in hovers],
                    [as_detection(row) for row in hovers], config,
                )["accuracy"]
    return out


def examples(results):
    before = {row["id"]: row for row in results["M1_matched"]}
    after = results["selective"]
    recovered = [row for row in after if row["active"] and row.get("correct")
                 and "error" not in before[row["id"]] and not before[row["id"]].get("correct")]
    false_snap = [row for row in after if not row["active"] and row.get("detected")]
    free = {row["id"]: row for row in results["free"]}
    false_snap = [row for row in false_snap if "error" not in free[row["id"]]
                  and row["tip_mm"] > free[row["id"]]["tip_mm"]]
    best = max(recovered, key=lambda row: before[row["id"]]["tip_mm"]-row["tip_mm"], default=None)
    worst = max(false_snap, key=lambda row: row["tip_mm"]-free[row["id"]]["tip_mm"], default=None)

    def details(row):
        return {key: row[key] for key in ("id", "family", "expected", "predicted", "readout",
                                         "tip_mm", "hand_mm", "max_strain", "reprojection_px")}

    return dict(recovered_contact=[details(before[best["id"]]), details(best)] if best else None,
                false_snap=[details(free[worst["id"]]), details(worst)] if worst else None)


def save_policy(output, policy):
    frozen = {k: policy[k] for k in ("legacy", "budget", "matched")}
    traces = {"M1 free-motion penalty": policy["m1_curve"]}
    for name in ("rejection_only", "selective"):
        method = policy[name]
        frozen[name] = dict(rerank_weight=method.weight, point=method.point, gate=method.gate.as_dict())
        traces[name] = method.curve
    fig = go.Figure()
    for name, curve in traces.items():
        fig.add_scatter(x=[r["hover_fp"] for r in curve], y=[r["accuracy"] for r in curve],
                        mode="lines", name=name, line_shape="hv")
    fig.add_vline(x=0.60, line_dash="dot")
    fig.update_layout(title="Grouped development contact/hover tradeoff", template="plotly_white",
                      xaxis=dict(title="Hover false-positive rate", tickformat=".0%"),
                      yaxis=dict(title="Exact finger + region on contacts", tickformat=".0%"))
    fig.write_html(output / "tradeoff.html")
    save(output / "tradeoff.json", traces)
    save(output / "frozen.json", frozen)


def run(original, fresh, benchmark, config, output: Path):
    development = [pair for pair in original if pair[0][1]["split"] == "dev"]
    regression = [pair for pair in original if pair[0][1]["split"] == "test"]
    policies = dict(mixed=learn(development, config), guitar=learn(
        [pair for pair in development if pair[0][0]["family"] == "guitar"], config))
    report = dict(metadata=metadata(benchmark), settings=config, experiments={})
    for name, dataset, policy in (
        ("regression", regression, "mixed"),
        ("fresh", fresh, "mixed"),
        ("guitar_transfer", [p for p in regression if p[0][0]["family"] != "guitar"], "guitar"),
        ("guitar_transfer_fresh", [p for p in fresh if p[0][0]["family"] != "guitar"], "guitar"),
    ):
        target = output / name
        target.mkdir(parents=True, exist_ok=True)
        save_policy(target, policies[policy])
        results = evaluate(dataset, policies[policy])
        summary = {method: metrics(rows) for method, rows in results.items()}
        for method, rows in results.items():
            save(target / f"{method}.jsonl.gz", rows)
        out = dict(methods=summary, paired=comparisons(results, benchmark), examples=examples(results))
        save(target / "summary.json", out)
        report["experiments"][name] = out
        print(f"{name}: {len(dataset)} observations", flush=True)
    save(output / "report.json", report)
