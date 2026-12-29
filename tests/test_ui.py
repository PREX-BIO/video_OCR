import os
import subprocess
import sys
from pathlib import Path

import pytest
from matplotlib.backend_bases import MouseEvent
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog

from grip_analysis.app import Window
from grip_analysis.demo import SimulatedPort
from grip_analysis.receiver import Receiver
from grip_analysis.storage import read_csv


def test_installed_demo_from_empty_directory(tmp_path):
    # pytest's src path must not mask a broken installed command or Qt plugin path.
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    env.pop("PYTHONPATH", None)
    executable = "grip-analysis.exe" if os.name == "nt" else "grip-analysis"
    launch = subprocess.run(
        [str(Path(sys.executable).with_name(executable)), "--demo"],
        cwd=tmp_path,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert launch.returncode == 0, launch.stderr
    assert not (tmp_path / "data").exists()


def test_interactive_demo(qtbot, tmp_path, monkeypatch):
    w = Window(tmp_path, True)
    qtbot.addWidget(w)
    w.show()
    qtbot.waitExposed(w)
    review = w.review
    assert w.stack.currentIndex() == 2 and "합성" in w.badge.text()
    assert review.picker.currentIndex() == 16 and "642" in review.result.text()
    assert review.pairs[16].t_adc_ms == pytest.approx(5000)
    chart = review.chart
    chart.draw()
    i, x, p = chart.targets[22]
    px, py = chart.bottom.transData.transform((x, p.approved_kg))
    for name in [
        "motion_notify_event",
        "button_press_event",
        "button_release_event",
        "scroll_event",
    ]:
        event = MouseEvent(name, chart, px, py, button=1, step=1)
        chart.callbacks.process(name, event)
    assert review.picker.currentIndex() == i
    assert all(line.get_visible() for line in chart.cursors)
    assert chart.top.get_xlim() == chart.bottom.get_xlim()
    a, b = chart.top.get_xlim()
    assert b - a < 4
    review.value.setValue(4.0)
    qtbot.mouseClick(review.fix, Qt.LeftButton)
    assert review.pairs[i].approved_kg == 4.0 and not review.pairs[i + 1].peak
    qtbot.mouseClick(review.exclude, Qt.LeftButton)
    assert not review.pairs[i].approved and review.pairs[i + 1].peak
    qtbot.mouseClick(review.restore, Qt.LeftButton)
    assert review.pairs[i].approved_kg == 4.0
    qtbot.mouseClick(review.save, Qt.LeftButton)
    assert len(w.store.revisions(w.run.run_id)) == 2
    assert not list(w.store.models.iterdir())
    path = tmp_path / "export.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(path), ""))
    qtbot.mouseClick(review.export_btn, Qt.LeftButton)
    assert len(read_csv(path)) == i + 1
    assert w.close()


def test_real_flow_with_mock_port(qtbot, tmp_path, monkeypatch, clip):
    w = Window(tmp_path)
    qtbot.addWidget(w)
    w.show()
    qtbot.waitExposed(w)
    assert not w.video.settings.isEnabled()
    assert w.run is None and not w.store.list_runs()

    class MockBoard(SimulatedPort):
        def close(self):
            self.closed = True

    board = MockBoard()
    monkeypatch.setattr("grip_analysis.capture_ui.connect", lambda name: Receiver(board, None))
    capture = w.capture
    capture.ports.addItem("mock")
    for e in capture.fields:
        e.setText("sim")
    qtbot.mouseClick(capture.link, Qt.LeftButton)
    qtbot.waitUntil(lambda: w.worker is None)
    assert capture.start.isEnabled() and not w.store.list_runs()
    qtbot.mouseClick(capture.start, Qt.LeftButton)
    capture.deadline -= 3
    capture.countdown()
    qtbot.waitUntil(lambda: w.worker is None)
    assert w.run.complete and len(w.samples) == 500
    assert w.stack.currentIndex() == 1
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(clip), ""))
    qtbot.mouseClick(w.video.attach, Qt.LeftButton)
    qtbot.waitUntil(lambda: w.worker is None and w.viewer is None)
    assert w.movie is not None
    w.video.chosen("lcd", [[40, 40], [400, 40], [400, 200], [40, 200]])
    w.video.chosen("led", [[9, 8], [23, 24]])
    assert not w.analysis.sync.lcd and not w.save()
    w.nav[2].click()
    assert w.stack.currentIndex() == 1 and len(w.store.revisions(w.run.run_id)) == 1
    w.video.analyze()
    qtbot.waitUntil(lambda: w.worker is None and w.viewer is None)
    assert len(w.analysis.readings) == 7 and not w.analysis.sync.confirmed
    # This short test clip has only 0.82 s of light for a 10 s mock board.
    assert w.analysis.sync.t_on is None and w.analysis.sync.t_off is None
    assert w.stack.currentIndex() == 1 and w.video.draft is None
    w.video.on.setValue(0.09)
    w.video.off.setValue(0.91)
    w.video.lag.setValue(0)
    w.video.review()
    qtbot.waitUntil(lambda: w.viewer is None)
    assert w.review.pairs[2].adc is not None
    assert not w.review.lcd.pixmap().isNull()
    w.review.select(2)
    w.review.approve.click()
    w.review.confirm.click()
    w.save()
    assert w.store.load(w.run.run_id).sync.confirmed
    w.open_run(w.run.run_id)
    qtbot.waitUntil(lambda: w.worker is None and w.viewer is None)
    assert w.review.pairs[2].approved
    w.goto(1)
    w.video.rotate(1)
    assert w.video.draft.rotation == 90 and w.analysis.sync.rotation == 0
    w.video.discard.click()
    assert w.video.draft is None and w.analysis.sync.confirmed and not w.dirty
    w.goto(3)
    assert w.training.choices.topLevelItemCount() == 1
    assert w.close() and board.closed


def test_standalone_and_missing_video(qtbot, tmp_path, monkeypatch, clip):
    w = Window(tmp_path)
    qtbot.addWidget(w)
    w.show()
    w.goto(1)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(clip), ""))
    w.video.alone.click()
    qtbot.waitUntil(lambda: w.worker is None and w.viewer is None)
    assert w.run.status == "video_only" and not w.samples
    assert w.review.timeline.isHidden()
    w.goto(1)
    w.video.slider.setValue(8)
    # Registration now reads the first frame of the second glyph directly.
    count = len(w.analysis.readings)
    assert w.video.add_reading.text() == "현재 판독 검토"
    w.video.add_reading.click()
    assert w.stack.currentIndex() == 2 and len(w.analysis.readings) == count
    assert w.review.pairs[w.review.current_index()].frame == 8
    assert w.review.value.value() == 0.10 and not w.dirty
    w.review.approve.click()
    w.goto(1)
    w.video.slider.setValue(9)
    assert w.video.add_reading.text() == "현재 프레임 판독 추가"
    w.video.add_reading.click()
    assert len(w.analysis.readings) == count + 1
    w.review.value.setValue(0.10)
    w.review.fix.click()
    assert not w.review.confirm.isEnabled() and w.review.pairs[0].adc is None
    w.save()
    qtbot.waitUntil(lambda: w.viewer is None)
    clip.unlink()
    w.open_run(w.run.run_id)
    qtbot.waitUntil(lambda: w.worker is None)
    assert w.movie is None and next(p for p in w.review.pairs if p.frame == 8).approved_kg == 0.1
    assert next(p for p in w.review.pairs if p.frame == 9).corrected_kg == 0.1
    w.close()


@pytest.mark.parametrize("stop", ["cancel", "disconnect", "usb", "file", "success"])
def test_start_countdown(qtbot, tmp_path, monkeypatch, stop):
    class Board(SimulatedPort):
        is_open = True
        commands = 0

        def write(self, command):
            self.commands += 1
            return super().write(command)

        def close(self):
            self.is_open = False

    w = Window(tmp_path)
    qtbot.addWidget(w)
    board = Board()
    c = w.capture
    c.connected(Receiver(board, None))
    for f in c.fields:
        f.setText("sim")
    t = 0
    c.clock = lambda: t
    assert board.commands == 0
    c.start.click()
    c.start.click()
    assert c.deadline == 3 and board.commands == 0 and "3초" in c.state.text()
    t = 2.99
    c.countdown()
    assert board.commands == 0
    if stop == "cancel":
        c.cancel.click()
    elif stop == "disconnect":
        c.link.click()
    elif stop == "usb":
        board.is_open = False
    elif stop == "file":

        def blocked():
            raise OSError("읽기 전용")

        monkeypatch.setattr(w.store, "check_writable", blocked)
    t = 3
    c.countdown()
    t = 8
    c.countdown()
    qtbot.waitUntil(lambda: w.worker is None)
    assert not c.timer.isActive()
    if stop == "success":
        assert board.commands == 1 and w.samples[0].elapsed_us == 12
        assert "ADC 저장 완료" in w.video.heading.text()
    else:
        assert board.commands == 0 and not w.store.list_runs()
    assert w.close()


def test_delayed_end(qtbot, tmp_path):
    from threading import Event

    allow_end = Event()

    class Board(SimulatedPort):
        def read(self, n):
            if self.data.startswith(b"END,"):
                if not allow_end.wait(0.05):
                    return b""
            elif b"END," in self.data[:n]:
                n = self.data.index(b"END,")
            return super().read(n)

        def close(self):
            pass

    w = Window(tmp_path)
    qtbot.addWidget(w)
    c = w.capture
    c.connected(Receiver(Board(), None))
    assert [e.text() for e in c.fields[:2]] == ["FSR UX400 Short", "10 kΩ"]
    assert c.chart.top.get_xlim() == (0, 10)
    assert c.progress.maximum() == 10_000_000 and c.progress.value() == 0
    for f in c.fields:
        f.setText("test")
    c.measure()
    c.deadline -= 3
    c.countdown()
    try:
        qtbot.waitUntil(lambda: "500  /  500" in c.counter.text())
        assert "9.980 / 10초" in c.counter.text() and "END 확인 대기" in c.state.text()
        assert c.progress.value() == 9_980_012
        assert c.chart.top.get_xlim() == (0, 10)
        assert c.chart.trace.get_xdata()[-1] == pytest.approx(9.980012)
        assert not c.start.isEnabled()
        c.measure()
        assert c.deadline is None and len(w.store.list_runs()) == 1
        assert not w.store.list_runs()[0].complete and w.stack.currentIndex() == 0
    finally:
        allow_end.set()
        qtbot.waitUntil(lambda: w.worker is None)
    assert w.run.complete and w.stack.currentIndex() == 1
    assert w.run.led_us == c.progress.value() == 10_000_000
    assert "500개" in w.video.details.text() and w.video.attach.isEnabled()
    assert w.video.lag.maximum() == 10_000
    w.goto(2)
    assert w.review.chart.top.get_xlim() == w.review.chart.bottom.get_xlim() == (0, 10)
    assert not list(w.store.training.iterdir())
    w.close()


def test_file_error_keeps_previous(qtbot, tmp_path, condition, clip, monkeypatch):
    w = Window(tmp_path)
    qtbot.addWidget(w)
    run = Receiver(SimulatedPort(), None).acquire(w.store, condition)
    w.open_run(run.run_id)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(clip), ""))
    w.video.attach.click()
    qtbot.waitUntil(lambda: w.worker is None and w.viewer is None)
    before = w.store.revisions(run.run_id)
    assert w.analysis.sync.t_on is None and w.analysis.sync.t_off is None
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", lambda *args: (str(tmp_path / "missing.mp4"), "")
    )
    w.video.attach.click()
    qtbot.waitUntil(lambda: w.worker is None)
    assert w.run.video == str(clip.resolve()) and w.run.complete
    assert before == w.store.revisions(run.run_id)
    assert w.movie.path == str(clip.resolve())
    w.close()


def test_reopen_legacy_run_without_converting_or_training(qtbot, tmp_path, condition):
    from grip_analysis.domain import Analysis, Run
    from grip_analysis.storage import read_json, write_json

    w = Window(tmp_path)
    qtbot.addWidget(w)
    old = Run(condition, complete=True, status="complete", count=1000, led_us=20_000_012)
    raw = w.store.create(old)
    meta = raw.parent / "run.json"
    original = read_json(meta)
    original.pop("acquisition")
    write_json(meta, original)
    (raw / "adc.csv").write_text(
        "index,elapsed_us,adc\n" + "".join(f"{i},{i * 20000 + 12},{i}\n" for i in range(1000))
    )
    w.store.save(old.run_id, Analysis())
    w.open_run(old.run_id)
    w.goto(2)
    assert w.review.chart.top.get_xlim() == (0, 20)
    assert w.review.chart.trace.get_xdata()[-1] == pytest.approx(19.980012)
    w.goto(3)
    assert w.training.choices.topLevelItem(0).isDisabled()
    assert read_json(meta) == original
    new = Receiver(SimulatedPort(), None).acquire(w.store, condition)
    w.open_run(new.run_id)
    w.goto(2)
    assert w.review.chart.top.get_xlim() == (0, 10)
    assert w.close()
