"""Log baseline, including the saved-model path used outside batch training."""

from dataclasses import asdict
from math import inf, log1p, nan

import pytest

from grip_analysis.alignment import WINDOW_MS
from grip_analysis.domain import Run
from grip_analysis.log_model import fit_log
from grip_analysis.preview import estimate, predict
from grip_analysis.single_compare import compatible_models
from grip_analysis.storage import write_json


def test_saved_log_model_roundtrip_and_range(store, condition):
    def response(kg):
        return 95 * log1p(kg / 0.04)

    data = [(response(x), x, 0.25) for x in (0.2, 0.8, 2, 5)]
    model = fit_log(data)
    assert model["kind"] == "log"
    assert (model["b"], model["c"]) == pytest.approx((95, 0.04), rel=1e-5)
    for adc, kg, _ in data:
        assert predict(model, adc) == pytest.approx(kg, rel=1e-5)
    for adc in (None, nan, response(0.1), response(5.01)):
        assert predict(model, adc) is None
    snapshot = {
        "model_id": "example",
        "created": "2026-01-01",
        "conditions": asdict(condition),
        "settings": {"feature": "median", "window_ms": WINDOW_MS},
        "model": model,
    }
    folder = store.models / snapshot["model_id"]
    folder.mkdir()
    write_json(folder / "model.json", snapshot)
    assert compatible_models(store, Run(condition)) == [snapshot]
    assert estimate(store.model("example"), condition, response(3.5)) == pytest.approx(3.5)


def test_log_minimizes_weighted_adc_residuals():
    data = [(0, 0, 1), (100, 1, 1), (150, 2, 1), (153, 3, 1), (160, 4, 3)]
    model = fit_log(data)
    assert predict(model, 0) == 0
    b, c = model["b"], model["c"]
    replicated = fit_log([*data[:-1], (160, 4, 1), (160, 4, 1), (160, 4, 1)])
    assert (b, c) == pytest.approx((replicated["b"], replicated["c"]))

    def loss(scale, curvature):
        return sum(w * (adc - scale * log1p(kg / curvature)) ** 2 for adc, kg, w in data)

    for factor in (0.999, 1.001):
        assert loss(b, c) < min(loss(b * factor, c), loss(b, c * factor))


@pytest.mark.parametrize(
    "data",
    [
        [],
        [(100, 1, 1)],
        [(100, 1, 1), (100, 2, 1)],
        [(120, 1, 1), (100, 1, 1)],
        [(150, 1, 1), (100, 2, 1)],
        [(100, 1, 1), (200, 2, 1), (300, 3, 1)],
        [(100, 1, 1), (150, nan, 1)],
        [(100, 1, 1), (inf, 2, 1)],
        [(100, 1, 1), (150, 2, 0)],
        [(100, 1, 1), (150, 2, -1)],
        [(100, 1, 1), (1024, 2, 1)],
    ],
)
def test_unusable_log_fit_is_explicit(data):
    with pytest.raises(ValueError, match="로그"):
        fit_log(data)


@pytest.mark.parametrize("b, c", [(1, 1), (0, 1), (inf, 3), (2, -1), (1, nan)])
def test_bad_or_overflowing_inverse_is_unavailable(b, c):
    assert predict({"kind": "log", "low": 0, "high": 1023, "b": b, "c": c}, 1023) is None
