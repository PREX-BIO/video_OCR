from fractions import Fraction

import av
import cv2 as cv
import numpy as np
import pytest

from grip_analysis.demo import display
from grip_analysis.ocr import decode_lcd, valid_display
from grip_analysis.video import green_panel, read_frame

VALUES = ["0.00", "0.05", "6.30", "9.95", "10.00", "12.05"]


def rotated(kg, angle):
    canvas = np.full((576, 720, 3), 36, dtype=np.uint8)
    panel = canvas[180:390, 90:630]
    panel[:] = [139, 220, 189]
    digits = display(kg, 4)
    digits[digits[:, :, 0] > 200] = [139, 220, 189]
    panel[21:208, 55:483] = cv.resize(digits, (428, 187))
    transform = cv.getRotationMatrix2D((360, 285), angle, 1)
    return cv.warpAffine(canvas, transform, (720, 576))


@pytest.mark.parametrize("text", VALUES + ["10.05", "99.99"])
def test_decimal_text(text):
    assert valid_display(text)


@pytest.mark.parametrize(
    "text", ["00.00", "123.45", "6.3", "6,30", ".00", "-0.05", "0.000", " 0.01"]
)
def test_invalid_text(text):
    assert not valid_display(text)


@pytest.mark.parametrize("angle", [0, 15, -15, 30, -30])
@pytest.mark.parametrize("text", VALUES)
def test_actual_pixels(text, angle):
    image = rotated(float(text), angle)
    roi = green_panel(image, 4)
    obs = read_frame(image, roi)
    assert obs.text == text and obs.kg == float(text), obs


def test_ambiguous_tens_and_dot():
    image = display(12.05, 4)
    assert not decode_lcd(image[:, 90:]).text
    faded = image.copy()
    faded[:, :90] = 0.2 * image[:, :90] + 0.8 * np.array([212, 241, 231])
    assert "십의 자리" in decode_lcd(faded).warning
    image[:, :90] = 255
    assert decode_lcd(image).kg is None
    image = display(9.95, 4)
    image[149:159, -190:-181] = [212, 241, 231]
    assert "소수점" in decode_lcd(image).warning
    assert (
        "잘림" in read_frame(image, np.float32([[-1, 0], [350, 0], [350, 150], [-1, 150]])).warning
    )


@pytest.fixture
def diagonal(tmp_path):
    path = tmp_path / "diagonal.mp4"
    with av.open(str(path), "w") as c:
        stream = c.add_stream("mpeg4", rate=20)
        stream.codec_context.width, stream.codec_context.height = 720, 576
        stream.codec_context.pix_fmt = "yuv420p"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        for i in range(240):
            kg = 0 if i < 60 else 9.95 if i < 120 else 10.0 if i < 170 else 10.05
            image = rotated(kg, -15)
            image[23:45, 25:47] = (255, 20, 16) if 20 <= i < 220 else 10
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts = i * 50
            frame.time_base = Fraction(1, 1000)
            c.mux(stream.encode(frame))
        c.mux(stream.encode())
    return path


def test_end_to_end_diagonal(qtbot, tmp_path, condition, monkeypatch, diagonal):
    from PySide6.QtWidgets import QFileDialog

    from grip_analysis.app import Window
    from grip_analysis.demo import SimulatedPort
    from grip_analysis.receiver import Receiver
    from grip_analysis.storage import Store
    from grip_analysis.video import Movie, guide

    store = Store(tmp_path / "experiment")
    first = Receiver(SimulatedPort(), None).acquire(store, condition)
    second = Receiver(SimulatedPort(), None).acquire(store, condition)
    before = [store.samples(r.run_id) for r in (first, second)]
    assert all(len(samples) == 500 for samples in before)
    assert first.led_us == 10_000_000
    w = Window(store.root)
    qtbot.addWidget(w)
    w.show()
    w.open_run(first.run_id)
    assert w.video.later.isVisible() and first.run_id in w.video.details.text()
    w.resize(1200, 800)
    assert "이 회차" in w.video.view.text()
    w.video.later.click()
    w.open_run(first.run_id)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: ("", ""))
    w.video.attach.click()
    assert not w.run.video and w.run.complete
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(diagonal), ""))
    w.video.attach.click()
    qtbot.waitUntil(lambda: w.worker is None and w.viewer is None, timeout=30000)
    assert w.run.run_id == first.run_id and w.stack.currentIndex() == 2, (
        w.statusBar().currentMessage()
    )
    assert [r.text for r in w.analysis.readings] == ["0.00", "9.95", "10.00", "10.05"]
    assert w.analysis.sync.t_on == pytest.approx(0.975)
    assert w.analysis.sync.t_off == pytest.approx(10.975)
    assert w.review.pairs[2].t_led_ms == pytest.approx(5025)
    assert all(r.adc is not None and r.approved for r in w.review.pairs[1:])
    assert w.analysis.sync.led_source == "red" and w.analysis.sync.clip
    assert not w.analysis.sync.confirmed and w.analysis.sync.lag_ms is None
    assert w.review.auto_count >= 3
    assert [row["frame"] for row in w.analysis.frames] == list(range(8, 232))
    assert all(20 <= r.frame < 220 for r in w.analysis.readings)
    assert w.video.slider.value() == 20
    w.video.jump_off.click()
    assert w.video.slider.value() == 220
    w.video.jump_on.click()
    w.review.select(1)
    w.review.value.setValue(9.94)
    w.review.fix.click()
    w.save()
    w.goto(1)
    movie = Movie.open(diagonal)
    corners = green_panel(movie.at(0), 4)
    w.video.chosen("lcd", corners.tolist())
    w.video.analyze()
    qtbot.waitUntil(lambda: w.worker is None and w.viewer is None, timeout=30000)
    s = store.load(first.run_id)
    assert s.sync.lcd == corners.tolist()
    assert s.sync.t_on == pytest.approx(0.975) and s.sync.t_off == pytest.approx(10.975)
    assert [f["seconds"] for f in s.frames] == movie.times[8:232]
    assert [f["pts"] for f in s.frames] == movie.pts[8:232]
    assert len(list((store.folder(first.run_id) / "media").glob("*.mp4"))) == 1
    assert any(e.kg == 9.94 for e in s.edits)
    assert guide(movie, s.sync, 145)[-1] == "10.00"
    assert [store.samples(r.run_id) for r in (first, second)] == before
    assert not store.revisions(second.run_id) and not store.run(second.run_id).video
    assert not list(store.training.iterdir())
    assert w.close()
