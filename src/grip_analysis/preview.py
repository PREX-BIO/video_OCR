"""Read-only model lookup, independent of training and optional PyTorch."""

from bisect import bisect_right
from dataclasses import asdict
from itertools import pairwise
from math import ceil, floor, isfinite, tanh
from operator import attrgetter

import numpy as np

from .alignment import WINDOW_MS, window
from .domain import Preview
from .protocol import ADC_MAX, INTERVAL_US, TIMING_TOLERANCE_US
from .single_fit import log_force
from .storage import child, read_csv

HISTORY_COUNT = 15
MODEL_NAMES = {
    "linear": "구간 선형",
    "isotonic": "단조 회귀",
    "log": "로그 회귀",
    "torch": "PyTorch",
    "torch_history": "PyTorch 시계열",
}


def history_at(samples, t_ms):
    """Last 15 consecutive board readings ending at or before the median's center."""
    if t_ms is None or not isfinite(t_ms) or t_ms < 0:
        return None
    target = t_ms * 1000
    stop = bisect_right(samples, target + 1e-6, key=attrgetter("elapsed_us"))
    if stop < HISTORY_COUNT:
        return None
    tail = samples[stop - HISTORY_COUNT : stop]
    if target - tail[-1].elapsed_us > INTERVAL_US + TIMING_TOLERANCE_US:
        return None
    if any(
        b.index != a.index + 1
        or abs(b.elapsed_us - a.elapsed_us - INTERVAL_US) > TIMING_TOLERANCE_US
        for a, b in pairwise(tail)
    ):
        return None
    return [s.adc for s in tail]


def adc_cell(adc):
    """Adjacent integer or half-integer medians share exactly one boundary.

    A median of integer readings is a multiple of 0.5. An arbitrary query
    between two possible medians maps to their shared boundary.
    """
    return ceil(2 * adc) / 2 - 0.25, floor(2 * adc) / 2 + 0.25


def predict(model, adc, history=None):
    if adc is None or not model["low"] <= adc <= model["high"]:
        return None
    ordered = model.get("ordered_curve")
    if ordered and model["kind"] != "torch_history":
        return float(np.interp(adc, ordered["x"], ordered["y"]))
    if model["kind"] == "log":
        return log_force(adc, model["b"], model["c"])
    if model["kind"] in ("torch", "torch_history"):
        if model["kind"] == "torch_history":
            if history is None:
                return None
            try:
                tail = np.asarray(history, dtype=float)
                center = np.asarray(model["center"], dtype=float)
                scale = np.asarray(model["scale"], dtype=float)
            except (TypeError, ValueError):
                return None
            if (
                tail.shape != (HISTORY_COUNT,)
                or center.shape != (HISTORY_COUNT + 1,)
                or scale.shape != center.shape
                or not np.all((tail >= 0) & (tail <= ADC_MAX))
                or not np.isfinite(center).all()
                or not np.all(np.isfinite(scale) & (scale > 0))
            ):
                return None
            value = (np.r_[adc, tail] - center) / scale
        else:
            value = np.array([(adc - model["center"]) / model["scale"]])
        for i, (weight, bias) in enumerate(model["layers"]):
            value = np.asarray(weight) @ value + bias
            if i + 1 < len(model["layers"]):
                value = np.tanh(value)
        if ordered:
            # History chooses a position inside this ADC's force interval.
            # Larger ADCs cannot enter a smaller ADC's interval, whatever the history.
            lower, upper = np.interp(adc_cell(adc), ordered["x"], ordered["y"])
            fraction = (tanh(float(value[0]) / 2) + 1) / 2
            return float(min(upper, lower + fraction * (upper - lower)))
        return max(0.0, float(value[0]))
    return float(np.interp(adc, model["x"], model["y"]))


def estimate(snapshot, conditions, adc, history=None):
    if not snapshot or not conditions or snapshot["conditions"] != asdict(conditions):
        return None
    return predict(snapshot["model"], adc, history)


def predict_at(model, samples, t_ms, width=WINDOW_MS):
    """Evaluate one centered window using the same timestamps as live acquisition."""
    if t_ms is None or not isfinite(t_ms) or t_ms < 0:
        return None, None
    values = window([s.elapsed_us for s in samples], samples, t_ms, width)
    if len(values) < 3:
        return None, None
    adc = float(np.median(values))
    history = history_at(samples, t_ms) if model["kind"] == "torch_history" else None
    return adc, predict(model, adc, history)


def live(snapshot, conditions, samples):
    if (
        not snapshot
        or not conditions
        or len(samples) < 3
        or snapshot["conditions"] != asdict(conditions)
    ):
        return None
    width = snapshot["settings"]["window_ms"]
    # Wait for the right side of the median window. The history itself ends at target.
    target = samples[-1].elapsed_us / 1000 - width
    return predict_at(snapshot["model"], samples, target, width)[1]


def _same_timing(store, run_id, revision, pairs):
    # Matching medians can come from different stretches of a time series.
    path = child(store.folder(run_id) / "analysis", revision) / "pairs.csv"
    saved = read_csv(path)
    return len(saved) == len(pairs) and all(
        row["reading_id"] == p.reading_id
        and (float(row["t_adc_ms"]) if row["t_adc_ms"] else None) == p.t_adc_ms
        for row, p in zip(saved, pairs, strict=True)
    )


def previews(store, run, pairs, revision=None):
    if not pairs:
        return []
    model = None
    unavailable = None
    if run.model_id:
        if revision:
            try:
                saved = store.load_previews(run.run_id, revision)
                if (
                    len(saved) == len(pairs)
                    and all(
                        v.model_id == run.model_id
                        and v.reading_id == p.reading_id
                        and v.adc == p.adc
                        for v, p in zip(saved, pairs, strict=True)
                    )
                    and _same_timing(store, run.run_id, revision, pairs)
                ):
                    return saved
            except (OSError, ValueError, KeyError):
                # An older revision may have no usable snapshot. Only use its pinned model.
                pass
        try:
            model = store.model(run.model_id)
            if model["settings"]["window_ms"] != WINDOW_MS:
                unavailable = "모델 전처리 불일치"
        except (OSError, ValueError, KeyError):
            unavailable = "모델 파일 확인 필요"
    samples = None
    if model and not unavailable and model["model"]["kind"] == "torch_history":
        samples = store.samples(run.run_id)
    result = []
    for pair in pairs:
        if unavailable:
            kg, source = None, unavailable
        elif model:
            history = history_at(samples, pair.t_adc_ms) if samples is not None else None
            kg = estimate(model, run.conditions, pair.adc, history)
            source = "적용 모델" if kg is not None else "범위·조건 미충족"
            if samples is not None and history is None and pair.adc is not None:
                source = f"연속 ADC {HISTORY_COUNT}개 필요"
        else:
            kg = pair.approved_kg if pair.peak and pair.adc is not None else None
            source = "영상 승인점" if kg is not None else "예상값 없음"
        result.append(Preview(pair.reading_id, pair.adc, kg, source, run.model_id))
    return result
