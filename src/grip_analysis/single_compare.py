"""Compare one run's observed peaks with a saved model, without fitting or activation."""

from dataclasses import asdict, dataclass
from math import isfinite
from statistics import fmean

from .alignment import WINDOW_MS
from .preview import predict
from .storage import child, read_json


@dataclass(frozen=True)
class Comparison:
    mae: float | None
    max_error: float | None
    count: int
    total: int
    provenance: str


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
        return (
            model["kind"] in ("linear", "isotonic", "torch")
            and model["low"] < model["high"]
            and all(
                isfinite(adc) and isfinite(predict(model, adc))
                for adc in (model["low"], model["high"])
            )
        )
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


def comparison(store, run, curve, snapshot):
    """Compare against observed kg only. Out-of-range points count toward total only."""
    if not _compatible(run, snapshot):
        raise ValueError("회차와 모델의 측정 조건 또는 ADC 전처리 설정을 확인하세요.")
    points = curve.used
    errors = [
        abs(value - point.kg)
        for point in points
        if (value := predict(snapshot["model"], point.adc)) is not None
    ]
    return Comparison(
        fmean(errors) if errors else None,
        max(errors, default=None),
        len(errors),
        len(points),
        _provenance(store, run.run_id, snapshot),
    )
