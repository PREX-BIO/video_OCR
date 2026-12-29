"""Read-only projections of persisted models, including pre-history training versions."""

import csv
from dataclasses import asdict
from itertools import pairwise
from math import ceil, floor, isfinite

from .preview import MODEL_NAMES, predict, predict_at
from .protocol import ADC_MAX, INTERVAL_US
from .storage import child, read_csv, read_json

ROLES = {"train": "학습", "validation": "검증", "test": "시험", "unused": "미사용"}


def reversals(rows, key):
    """Count ascending pairs only within a recording, never across gaps."""
    count = total = 0
    for a, b in pairwise(rows):
        if (
            a.get("run_id") == b.get("run_id")
            and a["predicted"] is not None
            and b["predicted"] is not None
            and b[key] > a[key]
        ):
            total += 1
            if b["predicted"] < a["predicted"]:
                count += 1
    return count, total


def read_artifact(path):
    try:
        data = read_json(path)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


class ModelResult:
    def __init__(self, store, snapshot, scores):
        self.store = store
        self.snapshot = snapshot
        self.scores = scores
        self.mid = snapshot["model_id"]
        self.winner = snapshot["model"]["kind"]
        self.candidates = {self.winner: snapshot["model"]}
        folder = child(store.models, self.mid)
        for key, candidate in read_artifact(folder / "candidates.json").items():
            if key in MODEL_NAMES and isinstance(candidate, dict) and candidate.get("kind") == key:
                self.candidates.setdefault(key, candidate)
        tid = snapshot.get("training_id")
        data = read_artifact(child(store.training, tid) / "manifest.json") if tid else {}
        if data.get("model_id") != self.mid or data.get("training_id", tid) != tid:
            data = {}
        self.groups = data.get("groups", {})
        self.roles = {
            rid: role for role, ids in data.get("split", {}).items() if role in ROLES for rid in ids
        }
        self.runs = {
            r.run_id: r
            for r in store.list_runs()
            if r.training_candidate and asdict(r.conditions) == snapshot["conditions"]
        }

    def points(self, kind):
        model = self.candidates[kind]
        return [
            {
                **pt,
                "run_id": rid,
                "role": self.roles.get(rid, "unused"),
                "predicted": predict(model, pt["adc"], pt.get("history")),
            }
            for rid, group in self.groups.items()
            for pt in group["points"]
        ]

    def curve(self, kind):
        model = self.candidates[kind]
        if kind == "torch_history":
            return []
        return [
            (adc, kg)
            for adc in range(max(0, ceil(model["low"])), min(ADC_MAX, floor(model["high"])) + 1)
            if (kg := predict(model, adc)) is not None and isfinite(kg)
        ]

    def observations(self, rid):
        # A held-out run must be drawn with the revision actually used for evaluation.
        # Old manifests have reading IDs, but no board time; recover it from pairs.csv.
        group = self.groups.get(rid)
        if group:
            points = group["points"]
            if all("time_ms" in p for p in points):
                return [(p["time_ms"], p["kg"]) for p in points]
            revision = group["revision"]
            approved = {p["id"]: p["kg"] for p in points}
        else:
            versions = self.store.revisions(rid)
            if not versions:
                return []
            revision = versions[-1]
            approved = None
        path = child(self.store.folder(rid) / "analysis", revision) / "pairs.csv"
        if not path.is_file():
            return []
        result = []
        for p in read_csv(path):
            if not p.get("t_adc_ms"):
                continue
            if approved is None:
                if p["peak"] != "True" or p["source"] != "lcd" or not p["approved_kg"]:
                    continue
                kg = float(p["approved_kg"])
            else:
                kg = approved.get(p["reading_id"])
            if kg is not None:
                result.append((float(p["t_adc_ms"]), kg))
        return result

    def timeline(self, kind, rid):
        if rid not in self.runs:
            raise ValueError("조건이 같은 측정 회차를 선택하세요.")
        model = self.candidates[kind]
        samples = self.store.samples(rid)
        if not samples:
            return []
        width = self.snapshot["settings"]["window_ms"]
        series = []
        for sample in samples:
            ms = sample.elapsed_us / 1000
            median, kg = predict_at(model, samples, ms, width)
            series.append(
                {
                    "time": ms / 1000,
                    "adc": sample.adc,
                    "median": median,
                    "predicted": kg,
                    "observed": None,
                }
            )
        for ms, kg in self.observations(rid):
            idx = min(range(len(samples)), key=lambda i: abs(samples[i].elapsed_us - ms * 1000))
            if abs(samples[idx].elapsed_us - ms * 1000) <= INTERVAL_US:
                series[idx]["observed"] = kg
        return series

    def score(self, kind):
        """Only show a holdout test score for its actual winner."""
        if cv := self.scores.get("cross_validation"):
            key = self.scores["criterion"]
            return ("회차별 교차검증" if key == "loto" else "사람별 교차검증"), cv[key][
                "scores"
            ].get(kind)
        if kind == self.winner:
            return "독립 시험", self.scores.get("test")
        return "검증", self.scores.get("validation", {}).get(kind)


def nearest_code(curve, kg):
    """Discrete nearest match, without forcing a possibly non-monotone inverse."""
    if not curve:
        return None
    values = [pair[1] for pair in curve]
    if not min(values) <= kg <= max(values):
        return None
    return min(curve, key=lambda pair: abs(pair[1] - kg))


def export_result(path, result, kind, curve, points, *, rid=None, series=None):
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "model_id",
                "kind",
                "row_type",
                "run_id",
                "role",
                "seconds",
                "raw_adc",
                "median_adc",
                "predicted_kgf",
                "observed_kgf",
                "reading_id",
            ]
        )
        common = [result.mid, kind]
        if series is not None:
            for s in series:
                writer.writerow(
                    [
                        *common,
                        "timeline",
                        rid,
                        result.roles.get(rid, "unused"),
                        s["time"],
                        s["adc"],
                        s["median"],
                        s["predicted"],
                        s["observed"],
                        "",
                    ]
                )
        else:
            for adc, kg in curve:
                writer.writerow([*common, "lookup", "", "", "", "", adc, kg, "", ""])
            for p in points:
                writer.writerow(
                    [
                        *common,
                        "peak",
                        p["run_id"],
                        p["role"],
                        p["time_ms"] / 1000 if p.get("time_ms") is not None else None,
                        "",
                        p["adc"],
                        p["predicted"],
                        p["kg"],
                        p["id"],
                    ]
                )
