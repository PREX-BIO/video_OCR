from copy import deepcopy

import pytest
from PySide6 import QtWidgets as W

from grip_analysis.app import Window
from grip_analysis.domain import Analysis, Run, Sync
from grip_analysis.ocr_ui import OcrDialog, status
from grip_analysis.video import Movie

LCD = [[40, 40], [400, 40], [400, 200], [40, 200]]
LED = [[9, 8], [23, 24]]


def wait(qtbot, w):
    qtbot.waitUntil(lambda: w.worker is None and w.viewer is None, timeout=10000)


@pytest.fixture
def window(qtbot, tmp_path, clip):
    def discard_test_edits(window):
        wait(qtbot, window)
        window.video.draft = None
        window.dirty = False

    w = Window(tmp_path / "session")
    qtbot.addWidget(w, before_close_func=discard_test_edits)
    w.show()
    movie = Movie.open(str(clip))
    run = Run(None, status="video_only", video=movie.path, reason="")
    w.store.create(run)
    cfg = Sync(t_on=0.11, t_off=0.90, lag_ms=10, video=movie.path, led=LED)
    rev = w.store.save(run.run_id, Analysis(cfg))
    w.open_run(run.run_id, rev, movie)
    wait(qtbot, w)
    return w


def test_mode_draft_and_cancel(qtbot, window):
    v = window.video
    saved = deepcopy(window.analysis.sync)
    v.backlight_mode.setCurrentIndex(v.backlight_mode.findData("off"))
    v.roi_mode.setCurrentIndex(v.roi_mode.findData("manual"))
    assert v.view.mode == "lcd" and v.draft.backlight_mode == "off"
    assert not v.advanced.isEnabled()
    v.analyze()
    assert window.worker is None
    v.chosen("lcd", LCD)
    assert v.roi_mode.currentData() == "manual"
    v.roi_mode.setCurrentIndex(v.roi_mode.findData("fixed"))
    assert v.draft.lcd == LCD
    v.roi_mode.setCurrentIndex(v.roi_mode.findData("auto"))
    assert not v.draft.lcd and v.draft.led == LED
    v.roi_mode.setCurrentIndex(v.roi_mode.findData("fixed"))
    assert not v.draft.lcd and v.draft.roi_mode == "fixed"
    v.discard.click()
    wait(qtbot, window)
    assert v.draft is None and window.analysis.sync == saved
    assert v.advanced.isEnabled()
    assert v.roi_mode.currentData() == v.backlight_mode.currentData() == "auto"
    assert len(window.store.revisions(window.run.run_id)) == 1


def test_reanalyze_and_inspect_both_pages(qtbot, window):
    v = window.video
    v.chosen("lcd", LCD)
    assert v.roi_mode.currentData() == "manual"
    v.roi_mode.setCurrentIndex(v.roi_mode.findData("fixed"))
    v.chosen("lcd", LCD)
    v.backlight_mode.setCurrentIndex(v.backlight_mode.findData("on"))
    v.analyze()
    wait(qtbot, window)
    cfg = window.store.load(window.run.run_id).sync
    assert cfg.roi_mode == "fixed" and cfg.backlight_mode == "on" and cfg.lcd == LCD
    assert cfg.led == LED and (cfg.t_on, cfg.t_off, cfg.lag_ms) == (0.11, 0.90, 10)
    assert v.draft is None and window.review.pairs
    before = deepcopy(window.analysis)
    for page, panel in ((2, window.review), (1, v)):
        window.goto(page)
        wait(qtbot, window)
        assert "수동 고정 ROI" in panel.ocr_status.text()
        assert panel.advanced.isVisible()
        panel.advanced.click()
        wait(qtbot, window)
        dialog = window.findChild(OcrDialog)
        assert dialog and dialog.isVisible()
        assert dialog.state.text() == panel.ocr_status.text()
        assert len(dialog.images) == 4 and all(
            not w.pixmap().isNull() for w in dialog.images.values()
        )
        assert dialog.table.rowCount() == 4 and dialog.table.item(1, 3).text() != "—"
        assert dialog.table.editTriggers() == W.QAbstractItemView.NoEditTriggers
        dialog.accept()
        qtbot.waitUntil(lambda: window.findChild(OcrDialog) is None)
        if page == 2:
            selected = panel.current_index()
            panel.frames[3].click()
            pair = panel.pairs[selected]
            assert window.analysis.photo_frames == {pair.reading_id: pair.frame + 1}
            assert panel.frames[3].isChecked() and window.dirty
            assert window.findChild(OcrDialog) is None
            panel.advanced.click()
            wait(qtbot, window)
            neighbor = window.findChild(OcrDialog)
            assert f"F{panel.pairs[selected].frame + 1:03d}" in neighbor.windowTitle()
            assert panel.current_index() == selected
            neighbor.accept()
            qtbot.waitUntil(lambda: window.findChild(OcrDialog) is None)
            panel.frames[2].click()
            assert window.analysis == before
            assert window.save()
    assert window.analysis == before and not window.dirty


def test_unsaved_mode_preview_uses_draft(qtbot, window, monkeypatch):
    calls = []

    def inspect(movie, cfg, index, record):
        calls.append((cfg, index, record))
        return {"record": {"frame": index, "warning": "저대비"}, "original": None}

    monkeypatch.setattr("grip_analysis.video.diagnostics", inspect)
    window.analysis.frames = [{"frame": 0, "kg": 0, "text": "0.00"}]
    window.video.backlight_mode.setCurrentIndex(window.video.backlight_mode.findData("off"))
    window.video.advanced.click()
    wait(qtbot, window)
    cfg, frame, record = calls[0]
    assert cfg.backlight_mode == "off" and frame == 0 and record is None
    dialog = window.findChild(OcrDialog)
    assert "미확정" in dialog.result.text() and "저대비" in dialog.warning.text()
    assert window.analysis.frames[0]["text"] == "0.00"
    dialog.accept()
    window.video.discard.click()
    wait(qtbot, window)


def test_frame_warning_and_legacy_display(qtbot):
    record = {
        "frame": 0,
        "kg": None,
        "backlight": "TRANSITION",
        "roi_source": "manual",
        "tracking_confidence": 0.71,
        "warning": "가림",
        "flags": ["가림", "반사광"],
        "segments": [[0.15] * 7] * 4,
        "digit_confidences": [0.9, 0.8, 0.7, 0.6],
        "color_weights": [0.4, 0.5, 0.6, 0.7],
    }
    dialog = OcrDialog(None, 0, Sync(), {"record": record})
    qtbot.addWidget(dialog)
    assert "전환 중" in status(record, Sync()) and "71%" in status(record, Sync())
    assert "미확정" in dialog.result.text()
    assert dialog.warning.text().count("가림") == 1 and "반사광" in dialog.warning.text()
    assert dialog.table.item(3, 2).text() == "60%"
    assert dialog.table.item(3, 11).text() == "70%"
    legacy = OcrDialog(None, 1, Sync(), {"record": {"kg": 3.21, "text": "3.21"}})
    qtbot.addWidget(legacy)
    assert "3.21 kg" in legacy.result.text() and "정보 없음" in legacy.state.text()
    assert not legacy.images and legacy.table.item(0, 1).text() == "공백"
    assert legacy.table.item(0, 3).text() == "—"
