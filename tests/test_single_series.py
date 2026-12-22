"""The time axis belongs to the Arduino, even if the LCD updates are sparse."""

import csv
import json
from math import isnan

import pytest

from grip_analysis.domain import Run, Sample, Sync
from grip_analysis.series_chart import SeriesChart
from grip_analysis.single_fit import fit_responses
from grip_analysis.single_run import Curve, Point
from grip_analysis.single_series import estimate_series, export_series


@pytest.fixture
def series(condition):
    run = Run(condition, complete=True, status="complete", count=6, led_us=10_000_012)
    sync = Sync(2.0, 12.1, lag_ms=123, confirmed=True)
    a = Point("F1", 150, 1, t_adc_ms=1000)
    b = Point("F2", 222.5, 2.45, t_adc_ms=2000)
    c = Point("F3", 450, 3, "과변동", t_adc_ms=3000)
    curve = Curve((a, b, c), (a, b), (150, 222.5), (1, 2.45), 1)
    fit = fit_responses(curve)["linear"]
    samples = tuple(
        Sample(i, t, code)
        for i, (t, code) in enumerate(
            [(8, 0), (20008, 100), (40012, 175), (60004, 850), (80004, 851), (100004, 172)]
        )
    )
    return run, "draft", sync, curve, fit, estimate_series(samples, fit)


def test_series_keeps_actual_times_and_codes_including_undefined_and_decreasing_samples(
    tmp_path, series
):
    csv_path, json_path = export_series(tmp_path / "실험", *series)
    assert csv_path.name == "실험.csv" and json_path.name == "실험.json"
    with csv_path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert [int(row["index"]) for row in rows] == list(range(6))
    assert [int(row["adc"]) for row in rows] == [0, 100, 175, 850, 851, 172]
    assert [int(row["elapsed_us"]) for row in rows] == [8, 20008, 40012, 60004, 80004, 100004]
    assert rows[2]["elapsed_s"] == "0.040012"
    assert [row["estimated_kgf"] for row in rows] == ["", "0", "1.5", "15", "", "1.44"]
    assert [row["status"] for row in rows] == [
        "undefined",
        "extrapolated",
        "in_range",
        "extrapolated",
        "outside_display",
        "in_range",
    ]
    info = json.loads(json_path.read_text(encoding="utf-8"))
    assert info["sample_count"] == 6 and info["csv"] == csv_path.name
    assert info["led_us"] == 10_000_012 and info["confirmed"] and info["applied_lag_ms"] == 123
    assert info["version"] == "draft" and info["run_id"] == series[0].run_id
    assert info["equation"]["fit_b"] == series[4].b
    assert info["equation"]["adc_rounding"] == "half_up"
    assert info["equation"]["inverse_formula"] == series[4].inverse_formula
    assert info["lcd_peaks"][1]["t_adc_ms"] == 2000
    assert info["lcd_peaks"][1]["estimated_adc"] == 223
    assert info["lcd_peaks"][1]["median_adc"] == 222.5
    assert info["lcd_peaks"][2]["estimated_adc"] is None
    assert info["lcd_peaks"][2]["excluded_reason"] == "과변동"


@pytest.mark.parametrize("existing", ["result.csv", "result.json"])
def test_pair_never_overwrites_or_leaves_half_an_export(tmp_path, series, existing):
    before = tmp_path / existing
    before.write_text("보존", encoding="utf-8")
    with pytest.raises(FileExistsError):
        export_series(tmp_path / "result.csv", *series)
    assert list(tmp_path.iterdir()) == [before] and before.read_text(encoding="utf-8") == "보존"


def test_series_chart_separates_peaks_and_gaps(series, qtbot):
    chart = SeriesChart(series[-1], series[3], 10)
    qtbot.addWidget(chart)
    assert list(chart.top.lines[0].get_ydata()) == [0, 100, 175, 850, 851, 172]
    assert list(chart.top.lines[0].get_xdata())[:3] == [8e-6, 0.020008, 0.040012]
    inside, outside, peaks, cursor = chart.bottom.lines
    assert all(isnan(line.get_ydata()[i]) for line in (inside, outside) for i in (0, 4))
    assert inside.get_ydata()[2] == pytest.approx(1.5) and isnan(outside.get_ydata()[2])
    assert outside.get_ydata()[3] == 15 and isnan(inside.get_ydata()[3])
    assert list(peaks.get_xdata()) == [1, 2] and list(peaks.get_ydata()) == [1, 2.45]
    assert not cursor.get_visible()
