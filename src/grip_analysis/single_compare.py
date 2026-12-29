"""Compare one run's observed peaks with a saved model, without fitting or activation."""

from dataclasses import asdict, dataclass
from math import isfinite
from statistics import fmean

import numpy as np

from .alignment import WINDOW_MS
from .preview import HISTORY_COUNT, MODEL_NAMES, history_at, predict
from .storage import child, read_json


@dataclass(frozen=True)
class Comparison:
    mae: float | None
    max_error: float | None
    count: int
    total: int
    provenance: str
    predictions: tuple[float | None, ...]


def _history_network(model):
    """Check the saved network without inventing a sequence to probe it."""
    size = HISTORY_COUNT + 1
    center, scale = np.asarray(model["center"]), np.asarray(model["scale"])
    if (
        center.shape != (size,)
        or scale.shape != (size,)
        or not np.isfinite(center).all()
        or not np.all(np.isfinite(scale) & (scale > 0))
    ):
        return False
    for weights, bias in model["layers"]:
        w, b = np.asarray(weights), np.asarray(bias)
        if b.ndim != 1 or not b.size or w.shape != (b.size, size):
            return False
        if not np.isfinite(w).all() or not np.isfinite(b).all():
            return False
        size = b.size
    return size == 1


def _compatible(run, snapshot):
    if not run or run.synthetic or not run.conditions or not isinstance(snapshot, dict):
        return False
    settings = snapshot.get("settings")
    if (
        snapshot.get("synthetic")
        or snapshot.get("conditions") != asdict(run.conditions)
        or not isinstance(settings, dict)
        or settings.get("window_ms") != WINDOW_MS
        or settings.get("feature") != "median"
    ):
        return False
    # Skip unusable calibration files without hiding other models in the list.
    try:
        model = snapshot["model"]
        bounds = model["low"], model["high"]
        if not all(map(isfinite, bounds)) or not model["low"] < model["high"]:
            return False
        if model["kind"] == "torch_history":
            return settings.get(
                "history_length", HISTORY_COUNT
            ) == HISTORY_COUNT and _history_network(model)
        return model["kind"] in MODEL_NAMES and all(isfinite(predict(model, adc)) for adc in bounds)
    except (KeyError, TypeError, ValueError, IndexError, ArithmeticError):
        return False


def compatible_models(store, run):
    """Return saved models for the same hardware and median ADC window, newest first."""
    if not run or run.synthetic or not run.conditions:
        return []
    models = []
    for path in store.models.glob("*/model.json"):
        try:
            snapshot = store.model(path.parent.name)
        except (OSError, ValueError):
            continue
        if (
            _compatible(run, snapshot)
            and snapshot.get("model_id") == path.parent.name
            and isinstance(snapshot.get("created"), str)
        ):
            models.append(snapshot)
    return sorted(models, key=lambda item: item["created"], reverse=True)


def _provenance(store, run_id, snapshot):
    """Split membership belongs to a run, even when viewing a different revision."""
    unknown = "이 회차 · 이력 미확인"
    try:
        tid = snapshot["training_id"]
        manifest = read_json(child(store.training, tid) / "manifest.json")
        if (
            manifest.get("training_id", tid) != tid
            or manifest.get("model_id") != snapshot["model_id"]
        ):
            return unknown
        split = manifest["split"]
        roles = {"train": "학습", "validation": "검증", "test": "시험"}
        if not all(isinstance(split[k], list) for k in roles):
            return unknown
        used = [label for k, label in roles.items() if run_id in split[k]]
        group = manifest.get("groups", {}).get(run_id)
        if not used:
            return unknown if group is not None else "이 회차 · 미사용"
        if len(used) != 1:
            return unknown
        revision = group.get("revision") if group else None
        return f"이 회차 · {used[0]}에 사용" + (f" ({revision})" if revision else "")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return unknown


def predict_point(model, point, samples):
    if point.reason:
        return None
    history = history_at(samples, point.t_adc_ms) if model["kind"] == "torch_history" else None
    return predict(model, point.adc, history)


def comparison(store, run, curve, snapshot, *, samples=None):
    """Compare against observed kg only. Out-of-range points count toward total only."""
    if not _compatible(run, snapshot):
        raise ValueError("회차와 모델의 측정 조건 또는 ADC 전처리 설정을 확인하세요.")
    model = snapshot["model"]
    if samples is None and model["kind"] == "torch_history":
        samples = store.samples(run.run_id)
    estimates = {p: predict_point(model, p, samples) for p in curve.used}
    errors = [abs(value - p.kg) for p, value in estimates.items() if value is not None]
    return Comparison(
        fmean(errors) if errors else None,
        max(errors, default=None),
        len(errors),
        len(curve.used),
        _provenance(store, run.run_id, snapshot),
        tuple(estimates.get(p) for p in curve.points),
    )
