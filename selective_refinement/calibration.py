"""Grouped development fitting and threshold selection."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .decision import train_gate


def grouped_folds(groups, strata, count, seed):
    by_stratum = defaultdict(set)
    for group, stratum in zip(groups, strata, strict=True):
        by_stratum[stratum].add(group)
    assignment = {}
    rng = np.random.default_rng(seed)
    offset = 0
    for stratum in sorted(by_stratum):
        groups_here = sorted(by_stratum[stratum])
        for i, group in enumerate(rng.permutation(groups_here)):
            if group in assignment:
                raise ValueError("A clean scene appears in two strata")
            assignment[group] = (offset + i) % count
        offset += len(groups_here)
    result = np.array([assignment[group] for group in groups])
    if len(np.unique(result)) != count:
        raise ValueError("Too few clean development scenes for all folds")
    return result


def tradeoff(scores, correct, active):
    valid = np.flatnonzero(np.isfinite(scores))
    if not len(valid):
        raise ValueError("No valid development scores")
    order = valid[np.argsort(-scores[valid], kind="stable")]
    rank = scores[order]
    ends = np.r_[np.flatnonzero(rank[:-1] != rank[1:]), len(rank) - 1]
    positives, hovers = active.sum(), (~active).sum()
    if not positives or not hovers:
        raise ValueError("Threshold selection needs contacts and hovers")
    thresholds = np.r_[np.nextafter(rank[0], np.inf), rank[ends]]
    accuracy = np.r_[0, np.cumsum(correct[order] & active[order])[ends] / positives]
    fpr = np.r_[0, np.cumsum(~active[order])[ends] / hovers]
    return [dict(threshold=float(t), accuracy=float(a), hover_fp=float(f))
            for t, a, f in zip(thresholds, accuracy, fpr, strict=True)]


def best_point(curve, budget):
    return max((row for row in curve if row["hover_fp"] <= budget + 1e-12),
               key=lambda row: (row["accuracy"], -row["hover_fp"], row["threshold"]))


@dataclass
class Policy:
    weight: float
    gate: object
    point: dict
    curve: list


def calibrate_policies(examples, config):
    infos = [example["info"] for example in examples]
    actual = np.array([example["key"] for example in examples])
    active = actual[:, 0] >= 0
    groups = [example["group"] for example in examples]
    strata = [(example["family"], enabled) for example, enabled in zip(examples, active)]
    fold_count = min(config["folds"], len(set(groups)))
    if fold_count < 2:
        raise ValueError("Need at least two independent development scenes")
    folds = grouped_folds(groups, strata, fold_count, config["fold_seed"])
    good = np.array([info is not None for info in infos])
    budget = config["hover_budget"]
    weights = config["rerank_weights"]

    features, wins = {}, {}
    for weight in weights:
        vectors, matches = [], []
        for info, key in zip(infos, actual):
            if info is None:
                vectors.append(np.zeros(7))
                matches.append(False)
                continue
            order = info.rank(weight)
            vectors.append(info.features(order))
            matches.append(np.array_equal(info.pairs[order[0]], key))
        features[weight], wins[weight] = np.asarray(vectors), np.asarray(matches)

    def best_weight(mask):
        return max(weights, key=lambda weight: (wins[weight][mask].sum(), -weight))

    def learn(rerank):
        oof = np.full(len(active), -np.inf)
        oof_wins = np.zeros(len(active), bool)
        fold_weights = []
        for fold in range(fold_count):
            train, held = good & (folds != fold), good & (folds == fold)
            weight = best_weight(train) if rerank else 0.0
            gate = train_gate(features[weight][train], active[train], config["logistic_l2"])
            oof[held] = gate.probability(features[weight][held])
            oof_wins[held] = wins[weight][held]
            fold_weights.append(weight)
        curve = tradeoff(oof, oof_wins, active)
        weight = best_weight(good) if rerank else 0.0
        gate = train_gate(features[weight][good], active[good], config["logistic_l2"])
        point = dict(best_point(curve, budget), fold_weights=fold_weights)
        return Policy(weight, gate, point, curve)

    removal, combined = learn(False), learn(True)
    advantage = np.array([
        info.energy[info.free] - info.energy[info.rank(0)[0]] if info is not None else -np.inf
        for info in infos
    ])
    curve = tradeoff(advantage, wins[0], active)
    return removal, combined, curve
