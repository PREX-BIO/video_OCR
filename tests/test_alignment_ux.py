"""Keyboard and one-action analysis on the alignment page."""

import pytest
from PySide6.QtCore import Qt

from grip_analysis.app import Window
from grip_analysis.domain import Analysis, Run, Sync
from grip_analysis.video import Movie


def wait(qtbot, w):
    qtbot.waitUntil(lambda: w.worker is None and w.viewer is None, timeout=10000)


@pytest.fixture
def aligned_page(qtbot, store, condition, clip):
    def close(w):
        wait(qtbot, w)
        w.video.draft = None
        w.dirty = False

    movie = Movie.open(clip)
    cfg = Sync(
        video=movie.path,
        lag_ms=12.5,
        roi_mode="fixed",
        lcd=[[40, 40], [400, 40], [400, 200], [40, 200]],
    )
    run = Run(condition, status="complete", complete=True, count=41, led_us=820_000)
    raw = store.create(run)
    (raw / "adc.csv").write_text(
        "index,elapsed_us,adc\n" + "".join(f"{i},{i * 20000 + 8},{i + 50}\n" for i in range(41))
    )
    rev = store.save(run.run_id, Analysis(cfg))
    w = Window(store.root)
    qtbot.addWidget(w, before_close_func=close)
    w.resize(1200, 800)
    w.show()
    w.open_run(run.run_id, rev, movie)
    wait(qtbot, w)
    return w


def test_alignment_navigation(qtbot, aligned_page):
    w = aligned_page
    v = w.video
    assert v.timing.isVisible() and v.optical.isVisible()
    assert not v.previous.isEnabled()
    v.slider.setFocus()
    qtbot.keyClick(v.slider, Qt.Key_Right)
    qtbot.keyClick(v.slider, Qt.Key_Right, Qt.ShiftModifier)
    assert v.slider.value() == v.number.value() == 11
    w.nav[1].setFocus()
    qtbot.keyClick(w.nav[1], Qt.Key_Left)
    assert v.number.value() == 10
    v.on.setFocus()
    qtbot.keyClick(v.on, Qt.Key_Right)
    assert v.number.value() == 10
    v.number.setFocus()
    v.number.selectAll()
    qtbot.keyClicks(v.number, "58")
    qtbot.keyClick(v.number, Qt.Key_Return)
    assert v.slider.value() == 58
    qtbot.keyClick(v.slider, Qt.Key_Right, Qt.ShiftModifier)
    assert v.number.value() == 59 and not v.next_frame.isEnabled()
    qtbot.mouseClick(v.slider, Qt.LeftButton, pos=v.slider.rect().center())
    assert 29 <= v.number.value() <= 30
    current = v.number.value()
    wait(qtbot, w)
    w.goto(0)
    qtbot.keyClick(w, Qt.Key_Left)
    assert v.slider.value() == current


def test_led_then_ocr_and_manual_override(qtbot, aligned_page, monkeypatch):
    w = aligned_page
    v = w.video
    calls = []

    def detect(movie, led_us, *_):
        calls.append(led_us)
        return [[9, 8], [23, 24]], 0.09, 0.91

    monkeypatch.setattr("grip_analysis.red_led.detect_red_led", detect)
    assert "LED" in v.apply.text() and not v.keep_led.isVisible()
    v.apply.click()
    wait(qtbot, w)
    assert calls == [820000] and w.analysis.sync.led_source == "red"
    assert w.analysis.readings and w.analysis.frames and w.stack.currentIndex() == 2
    assert w.analysis.sync.lag_ms == 12.5
    w.analysis.sync.confirmed = True
    w.goto(1)
    assert v.keep_led.isChecked()
    w.analysis.sync.confirmed = False
    v.reset()
    assert not v.keep_led.isChecked()
    v.jump_off.click()
    assert "소등 후" in v.phase.text()
    v.jump_on.click()
    assert "LED 켜짐" in v.phase.text()
    v.step(-1)
    assert "점등 전" in v.phase.text()
    v.stamp(v.on)
    edge = v.draft.t_on
    assert v.keep_led.isChecked()
    assert not v.to_review.isEnabled()
    v.apply.click()
    wait(qtbot, w)
    assert calls == [820000] and w.analysis.sync.t_on == edge
    assert w.analysis.sync.led_source == "manual"
    w.goto(1)
    assert v.keep_led.isChecked() and v.to_review.isEnabled()
    v.keep_led.click()
    v.apply.click()
    wait(qtbot, w)
    assert calls == [820000, 820000] and w.analysis.sync.t_on == 0.09
    w.goto(1)
    v.backlight_mode.setCurrentIndex(v.backlight_mode.findData("on"))
    assert v.keep_led.isChecked()
    v.apply.click()
    wait(qtbot, w)
    assert calls == [820000, 820000] and w.analysis.sync.backlight_mode == "on"


def test_led_manual_area_and_video_only(qtbot, aligned_page, monkeypatch):
    w = aligned_page
    v = w.video
    monkeypatch.setattr(
        "grip_analysis.red_led.detect_red_led", lambda *_: pytest.fail("Unexpected auto LED")
    )
    v.chosen("led", [[9, 8], [23, 24]])
    v.apply.click()
    wait(qtbot, w)
    assert w.analysis.sync.led_source == "roi" and w.analysis.readings
    assert w.analysis.sync.aligned(w.run) and v.keep_led.isChecked()
    movie = w.movie
    run = Run(None, status="video_only", video=movie.path)
    w.store.create(run)
    rev = w.store.save(run.run_id, Analysis(Sync(video=movie.path)))
    w.open_run(run.run_id, rev, movie)
    assert v.timing.isHidden() and "LED" not in v.apply.text()
    v.apply.click()
    wait(qtbot, w)
    assert w.analysis.readings and w.analysis.sync.t_on is None
