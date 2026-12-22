"""Quantization of the displayed regression, including close zoom and domain edges."""

from itertools import pairwise

import numpy as np
import pytest

from grip_analysis.single_fit import MAX_KG, Response
from grip_analysis.single_plot import RelationChart, _adc_steps
from grip_analysis.single_run import Curve, Point


def test_half_code_ties_and_zoom_inside_one_code():
    fit = Response("linear", 100, 50, None, 1, 4, 150, 300, 1, 0)
    xs, ys = _adc_steps(fit, 2.44, 2.49)
    assert xs == pytest.approx([2.44, 2.45, 2.47, 2.49])
    assert ys == [222, 223, 224, 225]
    assert _adc_steps(fit, 2.45, 2.451) == ([2.45, 2.451], [223, 223])


@pytest.mark.parametrize(
    "fit, start, end",
    [
        (Response("linear", -100, 100, None, 2, 3, 100, 200, 1, 0), 1, 11.23),
        (Response("log", 0, 20, 0.00001, 1, 3, 220, 270, 1, 0), 0, MAX_KG),
        (Response("saturation", 200, 500, 2, 1, 3, 350, 500, 1, 0), 0, MAX_KG),
    ],
)
def test_all_visible_integer_codes_and_no_invalid_plateau(fit, start, end):
    xs, ys = _adc_steps(fit, -1, MAX_KG + 1)
    assert (xs[0], xs[-1]) == pytest.approx((start, end))
    assert len(xs) == len(ys)
    assert set(ys) == set(range(fit.adc(start), fit.adc(end) + 1))
    assert all(isinstance(code, int) for code in ys)
    for (lo, hi), code in zip(pairwise(xs), ys[:-1], strict=True):
        assert lo < hi and fit.adc((lo + hi) / 2) == code


def test_plot_keeps_source_medians_and_does_not_duplicate_empty_support(qtbot):
    chart = RelationChart()
    qtbot.addWidget(chart)
    points = (Point("a", 100.5, 1), Point("b", 102.5, 3))
    curve = Curve(points, points, (100.5, 102.5), (1, 3), 1)
    fit = Response("linear", 99.5, 1, None, 1, 3, 100.5, 102.5, 1, 0)
    model = {"kind": "linear", "low": 100.5, "high": 102.5, "x": curve.x, "y": curve.y}
    chart.draw_curve(curve, fit, model)
    assert "kgf" in chart.ax.get_xlabel()
    assert list(chart.ax.collections[0].get_offsets()[:, 1]) == [100.5, 102.5]
    for line in chart.ax.lines:
        assert line.get_drawstyle().startswith("steps-")
        assert np.issubdtype(line.get_ydata().dtype, np.integer)
    assert list(chart.ax.lines[-1].get_ydata()) == [101, 102]

    unsupported = Response("linear", 99.5, 1, None, 1, 2, 100.5, 100.75, 1, 0)
    chart.draw_curve(curve, unsupported, None)
    assert len(chart.ax.lines) == 1
    assert chart.ax.lines[0].get_linestyle() == "--"
