"""Inspect synthetic saved-model views without training, files, or activation."""

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt

from grip_analysis.model_plot import ModelPlot, TimelinePlot
from grip_analysis.protocol import ADC_MAX


def position(plot, x, y):
    px, py = plot.ax.transData.transform((x, y)) / plot.device_pixel_ratio
    return QPoint(round(px), plot.height() - round(py))


def display(qtbot, chart):
    qtbot.addWidget(chart)
    chart.resize(660, 235)
    chart.show()
    qtbot.waitExposed(chart)
    chart.draw()
    return chart


def test_relation_uses_integer_adc_in_order_no_extrapolation(qtbot):
    chart = display(qtbot, ModelPlot())
    model = {
        "kind": "linear",
        "low": 100.5,
        "high": 600.5,
        "x": [100.5, 300, 450, 600.5],
        "y": [1, 4, 3, 5],
    }
    log = {"kind": "log", "low": 110, "high": 550, "b": 200, "c": 0.1}
    observations = [
        {"role": "train", "adc": 100.5, "kg": 1},
        {"role": "validation", "adc": 110, "kg": 1.3},
        {"role": "test", "adc": 120, "kg": 1.4},
    ]
    chart.draw_relation(model, observations, compare=log)
    chart.draw()
    model_line, log_line = chart.ax.lines
    assert list(model_line.get_ydata()) == list(range(101, 601))
    assert model_line.get_xdata()[199] == pytest.approx(4)
    assert model_line.get_xdata()[349] == pytest.approx(3)
    assert list(log_line.get_ydata()) == list(range(110, 551))
    assert len(chart.ax.collections) == 3 and chart.ax.get_ylim() == (0, ADC_MAX)
    assert "kgf" in chart.ax.get_xlabel() and chart.ax.get_ylabel() == "ADC"
    with qtbot.waitSignal(chart.adc_chosen) as signal:
        qtbot.mouseClick(chart, Qt.LeftButton, pos=position(chart, 1.3, 417))
    assert signal.args[0] == pytest.approx(417, abs=5)
    chart.mark(300, 4)
    assert chart._markers
    chart.mark(None, None)
    assert not chart._markers
    chart.enable_adc_zoom(True)
    assert chart.ax.get_ylim()[1] < ADC_MAX
    chart.show_all()
    assert chart.ax.get_ylim() == (0, ADC_MAX)
    chart.clear()
    assert not chart.ax.lines and not chart.ax.collections


def test_history_click_keeps_duplicate_adc_points_distinct(qtbot):
    chart = display(qtbot, ModelPlot())
    points = [
        {"kg": 1, "adc": 240, "predicted": None},
        {"kg": 2, "adc": 470, "predicted": 2.1},
        {"kg": 4, "adc": 470, "predicted": 3.8},
    ]
    chart.draw_relation({"kind": "torch_history", "low": 240, "high": 470}, points)
    chart.draw()
    assert not chart.ax.lines
    assert list(chart.ax.collections[0].get_offsets()[:, 0]) == [2.1, 3.8]
    for kg, expected in [(2.1, 1), (3.8, 2), (1, 0)]:
        with qtbot.waitSignal(chart.point_chosen) as signal:
            qtbot.mouseClick(
                chart, Qt.LeftButton, pos=position(chart, kg, 470 if expected else 240)
            )
        assert signal.args == [expected]
    chart.mark(470, 3.8, 4)
    assert list(chart.ax.lines[-1].get_xdata()) == [4, 3.8]
    chart.mark(None, None)
    assert not chart.ax.lines
    chart.draw_relation(
        {"kind": "isotonic", "low": 120, "high": 220, "x": [120, 220], "y": [1, 2]}, []
    )
    assert len(chart.ax.lines) == 1 and not chart.ax.collections
    chart.mark(120, 1)


def test_timeline_no_interpolation_across_missing_values(qtbot):
    chart = display(qtbot, TimelinePlot())
    rows = [
        {"time": i * 0.02, "adc": 200 + i, "predicted": None if i in (0, 5) else 0.05 * i}
        for i in range(51)
    ]
    rows[33]["observed"] = 1.9
    chart.draw_timeline(rows)
    chart.draw()
    assert chart.adc_ax.get_ylim() == (0, ADC_MAX)
    assert chart.adc_ax.yaxis.get_label_position() == "right"
    assert len(chart.ax.collections) == 1
    kg = chart.ax.lines[0].get_ydata()
    assert list(np.where(np.isnan(kg))[0]) == [0, 5]
    assert kg[4] == pytest.approx(0.2)
    assert chart.adc_ax.lines[0].get_ydata()[4] == 204
    with qtbot.waitSignal(chart.time_chosen) as signal:
        qtbot.mouseClick(chart, Qt.LeftButton, pos=position(chart, 0.6, 1.2))
    assert signal.args[0] == pytest.approx(0.6, abs=0.003)
    chart.mark_time(0.6)
    assert chart._cursor.get_visible()
    chart.zoom(0.3)
    chart.mark_time(0.04)
    assert chart.ax.get_xlim()[0] <= 0.04 <= chart.ax.get_xlim()[1]
    chart.draw_timeline([])
    assert not chart.ax.lines and not chart.adc_ax.lines


def test_timeline_distinguishes_model_input_from_raw_samples(qtbot):
    from grip_analysis.model_viewer import ModelViewer

    viewer = ModelViewer(None)
    qtbot.addWidget(viewer)
    chart = viewer.timeline
    viewer.mode.setCurrentIndex(1)
    viewer.series = [
        {"time": 0.00, "adc": 301, "median": 300.5, "predicted": 1.5, "observed": 1.55},
        {"time": 0.02, "adc": 320, "median": None, "predicted": None, "observed": None},
        {"time": 0.04, "adc": 302, "predicted": 1.6, "observed": None},
    ]
    chart.draw_timeline(viewer.series)
    raw, inputs = chart.adc_ax.lines
    assert list(raw.get_ydata()) == [301, 320, 302]
    np.testing.assert_allclose(inputs.get_ydata(), [300.5, np.nan, 302])
    assert inputs.get_label() != raw.get_label() and inputs.get_color() != raw.get_color()
    viewer.inspect()
    assert "입력 ADC 300.5 · 원본 ADC 301" in viewer.readout.text()
    assert "단조 제약" in viewer.readout.toolTip()
    viewer.position.setValue(1)
    assert "입력 ADC — · 원본 ADC 320" in viewer.readout.text()
    viewer.position.setValue(2)
    assert "입력 ADC 302 · 원본 ADC 302" in viewer.readout.text()


@pytest.mark.parametrize("chart_type", [ModelPlot, TimelinePlot])
def test_zoom_pan_reset(qtbot, chart_type):
    chart = display(qtbot, chart_type())
    if chart_type == ModelPlot:
        chart.draw_relation({"kind": "log", "low": 100, "high": 600, "b": 112.0, "c": 0.02}, [])
    else:
        chart.draw_timeline([{"time": i, "adc": 100 + i, "predicted": i} for i in range(11)])
    initial = chart.ax.get_xlim()
    qtbot.keyClick(chart, Qt.Key_Plus)
    a, b = chart.ax.get_xlim()
    assert initial[0] < a < b < initial[1]
    qtbot.keyClick(chart, Qt.Key_Right)
    assert chart.ax.get_xlim()[0] > a
    qtbot.keyClick(chart, Qt.Key_Home)
    assert chart.ax.get_xlim() == pytest.approx(initial)
