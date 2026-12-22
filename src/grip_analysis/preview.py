"""Read-only model lookup, independent of training and optional PyTorch."""

from dataclasses import asdict

import numpy as np

from .alignment import WINDOW_MS, window
from .domain import Preview


def predict(model, adc):
    if adc is None or not model["low"] <= adc <= model["high"]:
        return None
    if model["kind"] == "torch":
        value = np.array([(adc - model["center"]) / model["scale"]])
        for i, (weight, bias) in enumerate(model["layers"]):
            value = np.asarray(weight) @ value + bias
            if i + 1 < len(model["layers"]):
                value = np.tanh(value)
        return max(0.0, float(value[0]))
    return float(np.interp(adc, model["x"], model["y"]))


def estimate(snapshot, conditions, adc):
    if not snapshot or not conditions or snapshot["conditions"] != asdict(conditions):
        return None
    return predict(snapshot["model"], adc)


def live(snapshot, conditions, samples):
    if not snapshot or len(samples) < 3:
        return None
    width = snapshot["settings"]["window_ms"]
    times = [s.elapsed_us for s in samples]
    target = times[-1] / 1000 - width
    values = window(times, samples, target, width)
    if target < 0 or len(values) < 3:
        return None
    return estimate(snapshot, conditions, float(np.median(values)))


def previews(store, run, pairs, revision=None):
    if not pairs:
        return []
    model = None
    unavailable = None
    if run.model_id:
        if revision:
            try:
                saved = store.load_previews(run.run_id, revision)
                if len(saved) == len(pairs) and all(
                    v.model_id == run.model_id and v.reading_id == p.reading_id and v.adc == p.adc
                    for v, p in zip(saved, pairs, strict=True)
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
    result = []
    for pair in pairs:
        if unavailable:
            kg, source = None, unavailable
        elif model:
            kg = estimate(model, run.conditions, pair.adc)
            source = "적용 모델" if kg is not None else "범위·조건 미충족"
        else:
            kg = pair.approved_kg if pair.peak and pair.adc is not None else None
            source = "영상 승인점" if kg is not None else "예상값 없음"
        result.append(Preview(pair.reading_id, pair.adc, kg, source, run.model_id))
    return result
