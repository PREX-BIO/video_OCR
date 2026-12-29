"""Whole-trial and whole-person folds and out-of-fold force errors."""

from collections import defaultdict
from math import isfinite
from unicodedata import normalize

import numpy as np

from .preview import predict


def person_key(text):
    # Compose Hangul entered on different platforms and ignore incidental whitespace.
    return normalize("NFC", " ".join(text.split())).casefold()


def rows(groups, ids, *, history=False):
    """Keep all candidates on the same approved points and unit total weight per run."""
    for run_id in ids:
        points = groups[run_id]["points"]
        for p in points:
            features = [p["adc"], *p["history"]] if history else p["adc"]
            yield features, p["kg"], 1 / len(points)


def plan(groups, people):
    ids = sorted(groups)
    result = {"loto": {rid: [rid] for rid in ids}, "lopo": {}}
    by_person = defaultdict(list)
    for rid in ids:
        by_person[person_key(people.get(rid, ""))].append(rid)
    if "" in by_person:
        return result, f"측정자 미입력 {len(by_person[''])}회"
    if len(by_person) < 2:
        return result, "측정자 2명 이상 필요"
    for held in by_person.values():
        remaining = training_ids(groups, held)
        if len({adc for adc, _, _ in rows(groups, remaining)}) < 2:
            return result, "측정자 제외 후 학습 ADC 범위 부족"
    result["lopo"] = dict(sorted(by_person.items()))
    return result, ""


def training_ids(groups, held_out):
    return tuple(sorted(groups.keys() - set(held_out)))


def observations(model, data):
    if model is None:
        return []
    values = []
    for x, actual, _ in data:
        prediction = (
            predict(model, x[0], x[1:]) if model["kind"] == "torch_history" else predict(model, x)
        )
        if prediction is not None and isfinite(prediction):
            values.append((actual, prediction))
    return values


def summarize(values, total):
    score = {
        "evaluated": len(values),
        "total": total,
        "coverage": len(values) / total if total else 0,
        "mae": None,
        "rmse": None,
        "max": None,
        "r2": None,
        "within_05": None,
        "within_1": None,
    }
    if values:
        actual, predicted = np.asarray(values, dtype=float).T
        errors = np.abs(predicted - actual)
        ss = np.sum((actual - actual.mean()) ** 2)
        score.update(
            mae=float(errors.mean()),
            rmse=float(np.sqrt(np.mean(errors**2))),
            max=float(errors.max()),
            r2=float(1 - np.sum(errors**2) / ss) if np.ptp(actual) > 0 else None,
            within_05=float(np.mean(errors <= 0.5)),
            within_1=float(np.mean(errors <= 1.0)),
        )
    return score


def evaluate(model, data):
    return summarize(observations(model, data), len(data))


def compare(groups, folds, fitted, kinds):
    """Pool held-out observations once each. Never rank a partial fit as a win."""
    detail = []
    pooled = {k: [] for k in kinds}
    total = 0
    for label, test in folds.items():
        train = training_ids(groups, test)
        models, failures = fitted[train]
        count = sum(len(groups[rid]["points"]) for rid in test)
        total += count
        scores = {}
        for kind in kinds:
            data = rows(groups, test, history=kind == "torch_history")
            values = observations(models.get(kind), data)
            pooled[kind].extend(values)
            scores[kind] = summarize(values, count)
        detail.append(
            {
                "label": label,
                "train": list(train),
                "test": test,
                "scores": scores,
                "failures": failures,
            }
        )
    scores = {k: summarize(values, total) for k, values in pooled.items()}
    # All models use the same ADC limits within each split. If a fit failed or
    # couldn't predict a supported point, it cannot benefit from that omission.
    complete = fitted[tuple(sorted(groups))][0]
    ranked = [
        kind
        for kind in complete
        if scores[kind]["evaluated"]
        and all(
            kind not in fold["failures"]
            and fold["scores"][kind]["evaluated"] == fold["scores"]["isotonic"]["evaluated"]
            for fold in detail
        )
    ]
    best = min(ranked, key=lambda k: scores[k]["mae"], default=None)
    return {"folds": detail, "scores": scores, "best": best}
