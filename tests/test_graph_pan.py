import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication

from grip_analysis.app import Window


@pytest.fixture
def review(qtbot, tmp_path):
    window = Window(tmp_path, True)
    qtbot.addWidget(window)
    window.show()
    qtbot.waitExposed(window)
    window.review.chart.draw()
    return window.review


def position(chart, axes, x, y):
    # Matplotlib uses physical pixels from the bottom left, Qt uses logical pixels.
    px, py = axes.transData.transform((x, y))
    scale = chart.device_pixel_ratio
    return QPoint(round(px / scale), chart.height() - round(py / scale))


def wheel(chart, *, angle=(0, 0), pixels=(0, 0), modifier=Qt.NoModifier, phase=Qt.NoScrollPhase):
    ax = chart.top
    pos = position(chart, ax, sum(ax.get_xlim()) / 2, sum(ax.get_ylim()) / 2)
    event = QWheelEvent(
        pos,
        chart.mapToGlobal(pos),
        QPoint(*pixels),
        QPoint(*angle),
        Qt.NoButton,
        modifier,
        phase,
        False,
    )
    QApplication.sendEvent(chart, event)


@pytest.mark.parametrize(
    "gesture",
    [
        pytest.param({"angle": (120, 0)}, id="horizontal-wheel"),
        pytest.param({"angle": (0, 120), "modifier": Qt.ShiftModifier}, id="shift-wheel"),
        pytest.param({"pixels": (45, 2)}, id="trackpad-with-vertical-drift"),
    ],
)
def test_pan_preserves_zoom_and_selection(review, gesture):
    chart = review.chart
    selected = review.picker.currentIndex()
    a, b = chart.top.get_xlim()
    wheel(chart, **gesture)
    left, right = chart.top.get_xlim()
    assert left < a and right - left == pytest.approx(b - a)
    assert chart.bottom.get_xlim() == pytest.approx((left, right))
    assert review.picker.currentIndex() == selected
    assert review.time_bar.value() == round(left * 1000)


def test_trackpad_keeps_horizontal_axis_until_end(review):
    chart = review.chart
    wheel(chart, pixels=(20, 1), phase=Qt.ScrollBegin)
    wheel(chart, pixels=(1, 3), phase=Qt.ScrollUpdate)
    wheel(chart, phase=Qt.ScrollEnd)
    a, b = chart.top.get_xlim()
    assert a < 3 and b - a == pytest.approx(4)
    wheel(chart, pixels=(0, 12), phase=Qt.ScrollBegin)
    left, right = chart.top.get_xlim()
    assert a < left < right < b


def test_time_bar_and_zoom_controls(review, qtbot):
    chart, bar = review.chart, review.time_bar
    assert bar.isVisible() and (bar.value(), bar.pageStep(), bar.maximum()) == (3000, 4000, 6000)
    review.later.click()
    assert chart.top.get_xlim() == pytest.approx((3.8, 7.8))
    review.earlier.click()
    assert chart.bottom.get_xlim() == pytest.approx((3, 7))
    review.zoom_buttons[1].click()
    assert (bar.value(), bar.pageStep()) == (3750, 2500)
    bar.setValue(bar.maximum())
    assert chart.top.get_xlim() == chart.bottom.get_xlim() == (7.5, 10)
    assert review.time_label.text() == "7.50 – 10.00초" and not review.later.isEnabled()
    qtbot.keyClick(bar, Qt.Key_Home)
    assert chart.top.get_xlim() == (0, 2.5) and not review.earlier.isEnabled()
    review.select(16)
    assert bar.value() == 3750
    review.zoom_buttons[2].click()
    assert chart.top.get_xlim() == chart.bottom.get_xlim() == (0, 10)
    assert not bar.isEnabled() and not review.earlier.isEnabled() and not review.later.isEnabled()


def test_vertical_zoom_and_pan_limits(review):
    chart = review.chart
    a, b = chart.top.get_xlim()
    wheel(chart, angle=(0, 120))
    left, right = chart.top.get_xlim()
    assert a < left < right < b
    width = right - left
    wheel(chart, angle=(-120, 0))
    assert chart.top.get_xlim()[0] > left
    for edge, delta, limits in [(0, 120, (0, width)), (10, -120, (10 - width, 10))]:
        chart.zoom(1, edge, center=True)
        wheel(chart, angle=(delta, 0))
        assert chart.top.get_xlim() == pytest.approx(limits)
        assert chart.bottom.get_xlim() == pytest.approx(limits)


def drag(qtbot, chart, start, end):
    qtbot.mousePress(chart, Qt.LeftButton, pos=start)
    qtbot.mouseMove(chart, pos=end)
    qtbot.mouseRelease(chart, Qt.LeftButton, pos=end)


def test_drag_time_bar_thumb(review, qtbot):
    bar = review.time_bar
    assert bar.width() > review.timeline.width() / 2
    center = bar.rect().center()
    drag(qtbot, bar, center, center + QPoint(60, 0))
    a, b = review.chart.top.get_xlim()
    assert a > 3 and b - a == pytest.approx(4)
    assert review.chart.bottom.get_xlim() == pytest.approx((a, b))
    assert review.picker.currentIndex() == 16


def test_drag_before_first_approved_peak(review, qtbot):
    chart = review.chart
    chart.render(review.main.samples, [], limits=(3, 7))
    start = position(chart, chart.top, 5, 642)
    drag(qtbot, chart, start, start + QPoint(90, 0))
    left, right = chart.top.get_xlim()
    assert left < 3 and right - left == pytest.approx(4)
    assert chart.bottom.get_xlim() == pytest.approx((left, right))


def test_drag_does_not_pick_but_click_still_does(review, qtbot):
    chart = review.chart
    selected = review.picker.currentIndex()
    i, x, pair = chart.targets[22]
    assert i != selected
    start = position(chart, chart.bottom, x, pair.approved_kg)
    a, b = chart.top.get_xlim()
    drag(qtbot, chart, start, start - QPoint(90, 0))
    left, right = chart.top.get_xlim()
    assert left > a and right - left == pytest.approx(b - a)
    assert chart.bottom.get_xlim() == pytest.approx((left, right))
    assert review.picker.currentIndex() == selected

    point = position(chart, chart.bottom, x, pair.approved_kg)
    qtbot.mouseClick(chart, Qt.LeftButton, pos=point)
    assert review.picker.currentIndex() == i


def test_interval_overlay_is_inspection_only(review, qtbot):
    from copy import deepcopy

    w = review.main
    chart = review.chart
    before = deepcopy((w.analysis, w.samples, review.pairs, chart.targets))
    selected = review.current_index()
    assert review.peak_view.isChecked() and not chart.intervals
    assert not review.interval_step.isVisible()
    chart.zoom(0.48, 5, center=True)
    limits = chart.top.get_xlim()

    review.interval_view.click()
    qtbot.waitUntil(review.interval_info.isVisible)
    chart.draw()
    assert review.interval_step.currentData() == 100
    assert chart.bottom.get_xlim() == limits
    assert chart.intervals
    p = next(p for p in chart.intervals if p.x == 5.35)
    assert p.reading_id != review.pairs[selected].reading_id
    point = position(chart, chart.bottom, p.x, p.kg)
    qtbot.mouseMove(chart, point)
    qtbot.waitUntil(lambda: "표시 유지 중 ADC" in review.interval_info.text())
    qtbot.mouseClick(chart, Qt.LeftButton, pos=point)
    qtbot.mouseMove(chart, position(chart, chart.top, 5.24, 640))
    assert f"{p.kg:.2f} kg" in review.interval_info.text()
    assert chart._pinned == p
    assert review.current_index() == selected and not w.dirty
    qtbot.mouseClick(chart, Qt.LeftButton, pos=point)
    assert not chart._pinned
    qtbot.mouseClick(chart, Qt.LeftButton, pos=point)
    qtbot.mouseClick(chart, Qt.LeftButton, pos=position(chart, chart.top, p.x, p.adc))
    assert not chart._pinned and review.current_index() == selected
    review.interval_step.setCurrentIndex(0)
    assert chart.intervals[1].x - chart.intervals[0].x == pytest.approx(0.05)
    assert all(p.x * 20 % 1 == pytest.approx(0.5) for p in chart.intervals)
    assert not chart._pinned and chart.top.get_xlim() == limits
    review.peak_view.click()
    assert not chart.intervals and not review.interval_info.isVisible()
    assert chart.top.get_xlim() == limits and review.current_index() == selected
    assert (w.analysis, w.samples, review.pairs, chart.targets) == before
    assert not w.dirty


def test_peak_still_edits_in_interval_view(review, qtbot):
    chart = review.chart
    review.interval_view.click()
    qtbot.waitUntil(review.interval_step.isVisible)
    chart.draw()
    i, x, p = chart.targets[22]
    assert any(point.reading_id == p.reading_id for point in chart.intervals)
    qtbot.mouseClick(chart, Qt.LeftButton, pos=position(chart, chart.bottom, x, p.approved_kg))
    assert review.current_index() == i
    review.unapprove.click()
    assert review.interval_view.isChecked()
    assert all(point.reading_id != p.reading_id for point in chart.intervals)
    assert all(row.reading_id != p.reading_id for _, _, row in chart.targets)
    assert not review.pairs[i].approved
    review.approve.click()
    assert review.pairs[i].approved
    assert any(point.reading_id == p.reading_id for point in chart.intervals)
