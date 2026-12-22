"""Single-run CSV preserves the measured peaks and separates the two query grids."""

import csv

import pytest

from grip_analysis.domain import Run, Sync
from grip_analysis.single_export import export_curve
from grip_analysis.single_fit import fit_responses
from grip_analysis.single_run import Curve, Point


@pytest.fixture
def curve():
    # ADC = 100 + 600 kg / (kg + 1), plus an observation rejected for quality.
    points = (
        Point("F001", 300, 0.5),
        Point("F002", 400, 1),
        Point("F003", 460, 1.5, "유지"),
        Point("F004", 500, 2),
        Point("F005", 550, 3),
        Point("F006", 580, 4),
        Point("F007", 600, 5),
        Point("F008", 625, 7),
        Point("F009", 662.5, 15),
    )
    used = tuple(p for p in points if not p.reason)
    return Curve(points, used, tuple(p.adc for p in used), tuple(p.kg for p in used), None)


def test_selected_equation_and_full_query_grids(tmp_path, condition, curve):
    fit = fit_responses(curve)["saturation"]
    path = tmp_path / "estimates.csv"
    export_curve(path, Run(condition), "r000001", Sync(), curve, fit=fit)
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    lookup = {float(r["adc"]): r for r in rows if r["row_type"] == "lookup"}
    forward = {float(r["curve_kg"]): r for r in rows if r["row_type"] == "curve"}
    assert list(lookup) == sorted([*range(1024), 662.5])
    assert list(forward) == [i / 100 for i in range(0, 1501, 5)]
    assert lookup[450]["inverse_status"] == "in_range"
    assert float(lookup[450]["single_kg"]) == pytest.approx(fit.kg(450))
    assert lookup[200]["inverse_status"] == "extrapolated"
    assert lookup[662.5]["single_kg"] == "15"
    assert lookup[663]["inverse_status"] == "outside_display"
    assert not lookup[663]["single_kg"]
    assert lookup[699]["inverse_status"] == "outside_display"
    assert not lookup[699]["single_kg"]
    assert lookup[1023]["inverse_status"] == "undefined" and not lookup[1023]["single_kg"]
    assert not lookup[450]["curve_kg"] and not lookup[450]["forward_status"]
    assert forward[1.25]["forward_status"] == "in_range"
    assert int(forward[1.25]["fitted_adc"]) == fit.adc(1.25)
    assert all(r["fitted_adc"].isdigit() for r in rows if r["fitted_adc"])
    assert forward[1.25]["adc_rounding"] == "half_up"
    assert forward[0]["forward_status"] == "extrapolated"
    assert forward[15]["forward_status"] == "in_range"
    assert not forward[1.25]["approved_kg"] and not forward[1.25]["adc"]
    assert not forward[1.25]["inverse_status"]
    for row in (rows[0], lookup[450], forward[1.25]):
        assert row["fit_kind"] == "saturation"
        assert row["formula"] == fit.formula and row["inverse_formula"] == fit.inverse_formula
        assert [float(row[key]) for key in ("fit_a", "fit_b", "fit_c")] == [fit.a, fit.b, fit.c]
        assert float(row["rmse_adc"]) == fit.rmse and float(row["r2"]) == fit.r2


def test_peak_residual_exclusions_and_prior_model_limits(tmp_path, condition, curve):
    path = tmp_path / "linear.csv"
    run = Run(condition)
    prior = {
        "model_id": "prior",
        "model": {"kind": "linear", "x": [350, 500], "y": [1, 3], "low": 350, "high": 500},
    }
    fit = fit_responses(curve)["linear"]
    export_curve(path, run, "draft", Sync(), curve, prior, fit)
    with path.open(encoding="utf-8-sig") as f:
        peaks = {r["reading_id"]: r for r in csv.DictReader(f) if r["row_type"] == "peak"}
    assert len(peaks) == len(curve.points)
    assert not peaks["F001"]["model_kg"] and not peaks["F001"]["single_minus_model_kg"]
    assert peaks["F004"]["model_kg"] == "3"
    assert float(peaks["F004"]["single_minus_model_kg"]) == pytest.approx(fit.kg(500) - 3)
    assert float(peaks["F004"]["residual_adc"]) == pytest.approx(500 - fit.adc(2))
    assert peaks["F003"]["excluded_reason"] == "유지"
    assert peaks["F003"]["approved_kg"] == "1.5" and peaks["F003"]["adc"] == "460"
    for key in ("model_kg", "single_kg", "fitted_adc", "residual_adc", "forward_status"):
        assert not peaks["F003"][key]
    with pytest.raises(FileExistsError):
        export_curve(path, run, "draft", Sync(), curve)


def test_omitting_equation_uses_first_fit_and_never_the_old_interpolator(
    tmp_path, condition, curve
):
    path = tmp_path / "default.csv"
    default = next(iter(fit_responses(curve).values()))
    export_curve(path, Run(condition), "draft", Sync(), curve)
    with path.open(encoding="utf-8-sig") as f:
        result = next(
            r for r in csv.DictReader(f) if r["row_type"] == "lookup" and r["adc"] == "680"
        )
    assert result["fit_kind"] == default.kind and curve.predict(680) is None
    assert float(result["single_kg"]) == pytest.approx(default.kg(680))
