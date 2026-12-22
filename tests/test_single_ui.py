"""Exercise the read-only single-run page without training or applying any model."""

import csv
import json
from copy import deepcopy
from dataclasses import asdict

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QNativeGestureEvent, QPointingDevice, QWheelEvent
from PySide6.QtWidgets import QApplication, QFileDialog

from grip_analysis.app import Window
from grip_analysis.domain import Analysis, Reading, Run, Sync
from grip_analysis.series_ui import SeriesDialog
from grip_analysis.storage import write_json


@pytest.fixture
def window(qtbot, store, condition):
    run = Run(condition, status="complete", complete=True, count=500, led_us=10_000_000)
    raw = store.create(run)
    (raw / "adc.csv").write_text(
        "index,elapsed_us,adc\n" + "".join(f"{i},{i * 20000 + 5},{i + 100}\n" for i in range(500))
    )
    data = Analysis(Sync(1, 11), [Reading(i, i + 1, float(i)) for i in (1, 2, 3, 4)])
    for reading in data.readings:
        data.change(reading.reading_id, "approve")
    store.save(run.run_id, data)
    data.change("F003", "correct", 3.5)
    store.save(run.run_id, data)
    w = Window(store.root)
    qtbot.addWidget(w, before_close_func=lambda w: setattr(w, "dirty", False))
    w.resize(1200, 800)
    w.show()
    w.open_run(run.run_id, "r000001")
    w.goto(3)
    qtbot.waitExposed(w)
    return w


def plot_position(chart, kg, adc):
    px, py = chart.ax.transData.transform((kg, adc))
    scale = chart.device_pixel_ratio
    return QPoint(round(px / scale), chart.height() - round(py / scale))


def wheel(chart, pos, *, angle=(0, 0), pixels=(0, 0), modifier=Qt.NoModifier):
    event = QWheelEvent(
        pos,
        chart.mapToGlobal(pos),
        QPoint(*pixels),
        QPoint(*angle),
        Qt.NoButton,
        modifier,
        Qt.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(chart, event)


@pytest.mark.parametrize("delta", [{"angle": (0, 120)}, {"pixels": (1, 30)}])
def test_zoom_anchors_pointer_and_keeps_adc_scale(window, delta):
    chart = window.training.single.plot
    chart.draw()
    left, right = chart.ax.get_xlim()
    pos = plot_position(chart, 1.5, 300)
    wheel(chart, pos, **delta)
    a, b = chart.ax.get_xlim()
    assert left < a < 1.5 < b < right
    assert abs(plot_position(chart, 1.5, 300).x() - pos.x()) <= 1
    assert chart.ax.get_ylim() == (0, 1023)
    wheel(chart, pos, angle=(0, -120))
    c, d = chart.ax.get_xlim()
    assert d - c > b - a


@pytest.mark.parametrize(
    "gesture", [{"angle": (0, 120), "modifier": Qt.ShiftModifier}, {"pixels": (40, 2)}]
)
def test_kg_pan_and_scrollbar_keep_zoom(window, gesture):
    s = window.training.single
    chart, bar = s.plot, s.kg_bar
    chart.zoom(0.4)
    chart.draw()
    a, b = chart.ax.get_xlim()
    assert bar.isVisible() and bar.isEnabled()
    previous = bar.value()
    wheel(chart, plot_position(chart, (a + b) / 2, 500), **gesture)
    left, right = chart.ax.get_xlim()
    assert left < a and right - left == pytest.approx(b - a)
    assert bar.value() < previous
    bar.setValue(bar.minimum())
    assert chart.ax.get_xlim() == pytest.approx((0, b - a))
    chart.pan_to(a)
    assert bar.value() == previous
    assert not window.dirty


def test_drag_does_not_change_lookup_and_click_still_picks(window, qtbot):
    s = window.training.single
    chart = s.plot
    s.lookup_adc(225)
    chart.zoom(0.5)
    chart.draw()
    a, b = chart.ax.get_xlim()
    start = plot_position(chart, 2, 200)
    end = start - QPoint(80, 0)
    qtbot.mousePress(chart, Qt.LeftButton, pos=start)
    qtbot.mouseMove(chart, pos=end)
    qtbot.mouseRelease(chart, Qt.LeftButton, pos=end)
    left, right = chart.ax.get_xlim()
    assert left > a and right - left == pytest.approx(b - a)
    assert s.direction.currentIndex() == 1 and s.adc.value() == 225
    qtbot.mouseClick(chart, Qt.LeftButton, pos=plot_position(chart, 3, 250))
    assert s.direction.currentIndex() == 0 and s.force.value() == 3
    assert chart.ax.get_xlim() == pytest.approx((left, right))


def test_kg_view_persists_for_fit_change_and_resets_for_version(window):
    s = window.training.single
    chart = s.plot
    initial = chart.ax.get_xlim()
    s.version_box.setCurrentText("r000002")
    s.fit_box.setCurrentIndex(s.fit_box.findData("linear"))
    chart.zoom(0.4)
    zoomed = chart.ax.get_xlim()
    s.force.setValue(2.25)
    assert chart.ax.get_xlim() == pytest.approx(zoomed)
    s.fit_box.setCurrentIndex(s.fit_box.findData("log"))
    assert s.fit.kind == "log"
    assert chart.ax.get_xlim() == pytest.approx(zoomed)
    chart.show_all()
    assert chart.ax.get_xlim() == pytest.approx(initial)
    chart.zoom(0.4)
    s.version_box.setCurrentText("r000001")
    assert chart.ax.get_xlim() == pytest.approx(initial)
    assert chart.ax.get_ylim() == (0, 1023)


def test_zoom_buttons_keyboard_and_query_following(window, qtbot):
    s = window.training.single
    chart = s.plot
    initial = chart.ax.get_xlim()
    s.focus.click()
    s.zoom_in.click()
    assert not s.focus.isChecked()
    a, b = chart.ax.get_xlim()
    s.later.click()
    assert chart.ax.get_xlim()[0] == pytest.approx(a + (b - a) / 5, abs=0.001)
    s.earlier.click()
    assert chart.ax.get_xlim() == pytest.approx((a, b), abs=0.001)
    s.lookup_kg(12)
    left, right = chart.ax.get_xlim()
    assert left < 12 < right and right - left == pytest.approx(b - a)
    qtbot.keyClick(chart, Qt.Key_Right)
    assert chart.ax.get_xlim()[0] > left
    qtbot.keyClick(chart, Qt.Key_Minus)
    assert chart.ax.get_xlim()[1] - chart.ax.get_xlim()[0] > b - a
    s.kg_bar.setValue(s.kg_bar.maximum())
    assert chart.ax.get_xlim()[1] == pytest.approx(15)
    assert not s.later.isEnabled()
    s.lookup_kg(2)
    qtbot.keyClick(chart, Qt.Key_Home)
    assert chart.ax.get_xlim() == pytest.approx(initial)
    assert chart.ax.get_ylim() == (0, 1023)


def test_kg_upper_limit_and_reverse_lookup(window):
    s = window.training.single
    assert s.force.maximum() == 15
    s.lookup_kg(15)
    assert s.estimate.text() == "ADC 850"
    s.plot.zoom(10)
    assert s.plot.ax.get_xlim() == (0, 15)
    s.lookup_adc(850)
    assert s.estimate.text() == "15.00 kgf"
    s.lookup_adc(851)
    assert s.estimate.text() == "15 kgf 초과"
    assert s.plot.ax.get_ylim() == (0, 1023)


def test_two_axis_pinch_drag_and_restore(window, qtbot):
    s = window.training.single
    chart = s.plot
    s.adc_zoom.click()
    chart.draw()
    bottom, top = chart.ax.get_ylim()
    assert 0 < bottom < 150 and 300 < top < 1023
    pos = plot_position(chart, 2, 200)
    pinch = QNativeGestureEvent(
        Qt.ZoomNativeGesture,
        QPointingDevice.primaryPointingDevice(),
        2,
        pos,
        chart.mapTo(window, pos),
        chart.mapToGlobal(pos),
        0.5,
        QPoint(),
    )
    QApplication.sendEvent(chart, pinch)
    lo, hi = chart.ax.get_ylim()
    assert bottom < lo < 200 < hi < top
    assert (plot_position(chart, 2, 200) - pos).manhattanLength() <= 2
    selection = s.force.value()
    qtbot.mousePress(chart, Qt.LeftButton, pos=pos)
    qtbot.mouseRelease(chart, Qt.LeftButton, pos=pos + QPoint(0, 30))
    assert chart.ax.get_ylim()[0] > lo and s.force.value() == selection
    chart.pan_to(99)
    s.reset_plot.click()
    assert chart.ax.get_xlim() == pytest.approx((0, 5))
    assert chart.ax.get_ylim() == (0, 1023)
    assert not s.adc_zoom.isChecked() and not window.dirty


def test_current_version_graph_query_and_draft(window, qtbot):
    w = window
    t = w.training
    s = t.single
    assert s.isVisible() and s.version == "r000001"
    assert "미확정" in s.notice.text() and not s.compare_box.isEnabled()
    assert len(s.curve.used) == 4 and s.curve.r == pytest.approx(1)
    assert s.fit.kind == "linear" and s.method.text().startswith("ADC = ")
    assert s.plot.ax.get_ylim() == (0, 1023)
    assert "kgf" in s.plot.ax.get_xlabel() and s.plot.ax.get_ylabel() == "ADC"
    assert s.table.topLevelItem(1).text(3) == "200"
    s.lookup_adc(222.5)
    assert s.adc.value() == 223
    s.force.setValue(2.75)
    assert s.estimate.text() == "ADC 238" and s.adc.value() == 238
    s.direction.setCurrentIndex(1)
    assert s.estimate.text() == "2.76 kgf"
    s.adc.setValue(225)
    assert s.estimate.text() == "2.50 kgf" and "측정 범위 안" in s.status.text()
    s.adc.setValue(500)
    assert s.estimate.text() == "8.00 kgf" and "외삽" in s.status.text()
    assert s.plot.ax.get_xlim()[1] > 8
    s.plot.draw()
    pos = plot_position(s.plot, 2, 200)
    qtbot.mouseClick(s.plot, Qt.LeftButton, pos=pos)
    assert s.force.value() == 2 and s.estimate.text() == "ADC 200"
    assert "실측 ADC" in s.observed.text()
    a, b = s.plot.ax.get_xlim()
    s.focus.click()
    c, d = s.plot.ax.get_xlim()
    assert a < c < 2 < d < b and s.plot.ax.get_ylim() == (0, 1023)
    qtbot.mouseClick(
        s.table.viewport(),
        Qt.LeftButton,
        pos=s.table.visualItemRect(s.table.topLevelItem(0)).center(),
    )
    assert s.direction.currentIndex() == 1 and s.estimate.text() == "1.00 kgf"
    s.version_box.setCurrentText("r000002")
    assert s.curve.predict(225) == pytest.approx(2.75)
    assert s.fit_box.findData("log") >= 0
    s.fit_box.setCurrentIndex(s.fit_box.findData("log"))
    assert "ln(" in s.method.text() and "exp(" in s.method.text()
    assert "직선식" in s.alternatives.text()
    s.adc.setValue(350)
    assert s.estimate.text() == f"{s.fit.kg(350):.2f} kgf" and "외삽" in s.status.text()
    assert w.revision == "r000001" and not w.dirty
    t.batch_button.click()
    assert t.choices.isVisible() and t.choices.topLevelItemCount() == 1
    t.single_button.click()
    assert s.version == "r000002"
    w.goto(2)
    w.review.select(2)
    w.review.value.setValue(3.8)
    w.review.fix.click()
    w.goto(3)
    assert s.version == "draft" and s.curve.predict(225) == pytest.approx(2.9)
    assert w.dirty and len(w.store.revisions(w.run.run_id)) == 2
    assert not list(w.store.models.iterdir()) and not list(w.store.training.iterdir())


def test_compare_without_activation_and_export(window, tmp_path, monkeypatch):
    w = window
    before = deepcopy(w.analysis)
    mid = "prior"
    folder = w.store.models / mid
    folder.mkdir()
    snap = {
        "model_id": mid,
        "training_id": "training1",
        "created": "2026-09-01T09:00:00+00:00",
        "conditions": asdict(w.run.conditions),
        "settings": {"feature": "median", "window_ms": 50},
        "model": {"kind": "linear", "x": [175, 275], "y": [1, 3], "low": 175, "high": 275},
    }
    write_json(folder / "model.json", snap)
    write_json(folder / "metrics.json", {"status": "임시", "test": {"mae": None}, "validation": {}})
    manifest = w.store.training / "training1"
    manifest.mkdir()
    write_json(
        manifest / "manifest.json",
        {"model_id": mid, "split": {"train": ["other"], "validation": [], "test": []}},
    )
    w.goto(3)
    s = w.training.single
    s.compare_box.setCurrentIndex(1)
    assert s.comparison.isVisible() and not s.table.isColumnHidden(4)
    assert "미사용" in s.metrics.text()
    assert s.score.count == 2 and s.score.total == 4 and s.score.mae == pytest.approx(0.5)
    assert s.table.topLevelItem(1).text(4) == "1.50"
    s.lookup_adc(225)
    assert s.estimate.text() == "2.50 kgf" and "+0.50 kgf" in s.previous.text()
    s.adc.setValue(150)
    assert "범위 밖" in s.previous.text()
    target = tmp_path / "single.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(target), ""))
    s.export_btn.click()
    original = target.read_bytes()
    with target.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert sum(row["row_type"] == "peak" for row in rows) == 4
    lookup = {int(row["adc"]): row for row in rows if row["row_type"] == "lookup"}
    assert set(lookup) == set(range(1024))
    assert lookup[500]["inverse_status"] == "extrapolated" and lookup[500]["single_kg"] == "8"
    assert lookup[0]["inverse_status"] == "undefined" and lookup[0]["single_kg"] == ""
    assert lookup[225]["fit_kind"] == "linear"
    assert lookup[150]["model_kg"] == "" and lookup[225]["approved_kg"] == ""
    assert lookup[225]["version"] == "r000001" and lookup[225]["lag_ms"] == ""
    assert float(lookup[225]["single_minus_model_kg"]) == 0.5
    assert lookup[225]["comparison_model"] == mid
    s.export_btn.click()
    assert target.read_bytes() == original
    s.compare_box.setCurrentIndex(0)
    assert s.score is None and s.comparison.isHidden() and s.table.isColumnHidden(4)
    assert w.analysis == before and not w.dirty and w.store.active()["model_id"] is None
    assert len(w.store.revisions(w.run.run_id)) == 2


def test_empty_unapproved_and_demo(tmp_path, qtbot, window):
    w = window
    w.open_run(w.run.run_id, "r000002")
    w.analysis.edits.clear()
    w.dirty = True
    w.goto(3)
    s = w.training.single
    assert s.error.isVisible() and s.curve is None and not s.export_btn.isEnabled()
    assert not s.series_btn.isEnabled() and not s.samples
    s.version_box.setCurrentText("r000001")
    assert s.export_btn.isEnabled()
    for demo in (False, True):
        other = Window(tmp_path / str(demo), demo)
        qtbot.addWidget(other)
        other.show()
        other.goto(3)
        panel = other.training.single
        assert panel.isVisible()
        if demo:
            assert panel.curve and "합성" in panel.notice.text()
        else:
            assert not panel.curve and panel.error.isVisible()


def test_series_previews_selected_revision_and_exports_all_samples_even_when_zoomed(
    window, qtbot, tmp_path, monkeypatch
):
    s = window.training.single
    s.version_box.setCurrentText("r000002")
    s.fit_box.setCurrentIndex(s.fit_box.findData("log"))
    s.series_btn.click()
    dialog = s.findChild(SeriesDialog)
    qtbot.waitExposed(dialog)
    assert len(dialog.points) == 500 and dialog.fit is s.fit
    dialog.zoom_in.click()
    dialog.bar.setValue(dialog.bar.maximum())
    a, b = dialog.chart.bottom.get_xlim()
    assert 0 < a < b == 10
    assert dialog.chart.top.get_xlim() == (a, b)
    dialog.chart.draw()
    x, y = dialog.chart.top.transData.transform((8, 500))
    scale = dialog.chart.device_pixel_ratio
    qtbot.mouseClick(
        dialog.chart,
        Qt.LeftButton,
        pos=QPoint(round(x / scale), dialog.chart.height() - round(y / scale)),
    )
    assert "8.000005초" in dialog.readout.text() and "ADC 500" in dialog.readout.text()
    path = tmp_path / "points.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(path), ""))
    dialog.save_btn.click()
    assert "500개 저장 완료" in dialog.feedback.text()
    with path.open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 500 and rows[499]["elapsed_us"] == "9980005"
    assert float(rows[20]["estimated_kgf"]) == pytest.approx(s.fit.kg(120))
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["version"] == "r000002" and meta["equation"]["fit_kind"] == "log"
    assert meta["lag_ms"] is None and meta["applied_lag_ms"] == 0
    assert len(meta["lcd_peaks"]) == 4 and meta["lcd_peaks"][2]["approved_kgf"] == 3.5
    dialog.save_btn.click()
    assert "새 파일명" in dialog.feedback.text()
    dialog.close()
    assert window.revision == "r000001" and not window.dirty
    assert len(window.store.revisions(window.run.run_id)) == 2
