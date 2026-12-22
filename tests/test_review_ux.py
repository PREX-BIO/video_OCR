"""Navigate an actual Qt review page using a temporary video and saved approvals."""

from copy import deepcopy

import pytest
from PySide6.QtCore import Qt

from grip_analysis.app import Window
from grip_analysis.domain import Analysis, Reading, Run, Sync
from grip_analysis.video import Movie


def wait(qtbot, w):
    qtbot.waitUntil(lambda: w.viewer is None and w.worker is None, timeout=10000)


@pytest.fixture
def session(qtbot, store, condition, clip):
    def discard(w):
        wait(qtbot, w)
        w.dirty = False
        w.video.draft = None

    movie = Movie.open(clip)
    run = Run(condition, status="complete", complete=True, count=500, led_us=10_000_000)
    raw = store.create(run)
    (raw / "adc.csv").write_text(
        "index,elapsed_us,adc\n" + "".join(f"{i},{i * 20000 + 8},{i + 50}\n" for i in range(500))
    )
    sync = Sync(0, 10, lag_ms=0, video=movie.path)
    lcd = [[40, 40], [400, 40], [400, 200], [40, 200]]
    frames = [{"frame": i, "lcd": lcd} for i in range(60)]
    frames[8]["kg"] = 0.1
    readings = [
        Reading(i, movie.times[i], kg)
        for i, kg in ((7, 0), (13, 0.1), (22, 0.3), (28, None), (34, 0.5), (41, 1), (59, 1.7))
    ]
    data = Analysis(sync, readings, frames=frames)
    data.change("F007", "auto_approve")
    data.change("F022", "approve")
    data.change("F034", "correct", 0.51)
    data.change("F041", "exclude")
    data.change("F059", "auto_approve")
    data.sync.confirmed = True
    rev = store.save(run.run_id, data)
    w = Window(store.root)
    qtbot.addWidget(w, before_close_func=discard)
    w.resize(1200, 800)
    w.show()
    w.open_run(run.run_id, rev, movie)
    wait(qtbot, w)
    return w


def test_every_state_and_filtered_navigation(qtbot, session):
    w, r = session, session.review
    grid = r.overview
    assert r.states == [
        "자동 승인",
        "확인 필요",
        "승인",
        "확인 필요",
        "수정 승인",
        "제외",
        "자동 승인",
    ]
    assert len(grid.cells) == 7 and r.picker.count() == 2
    assert grid.cells[1].isChecked() and "승인 4 / 7개" in r.subtitle.text()
    assert grid.legend["제외"].isVisible() and not grid.legend["범위 밖"].isVisible()
    assert all(state in cell.toolTip() for state, cell in zip(r.states, grid.cells, strict=True))
    qtbot.keyClick(w, Qt.Key_Right)
    assert r.current_index() == 3 and not r.approve.isEnabled() and r.fix.isEnabled()
    qtbot.keyClick(w, Qt.Key_Left)
    assert r.current_index() == 1
    grid.cells[0].click()
    assert not r.only_pending.isChecked() and r.current_index() == 0
    assert "자동 승인" in r.state.text() and r.unapprove.isVisible() and r.approve.isHidden()
    qtbot.keyClick(r, Qt.Key_Up)
    assert r.current_index() == 3
    r.next_pending.click()
    assert r.current_index() == 1
    qtbot.keyClick(r, Qt.Key_Down)
    assert r.current_index() == 3
    r.previous_pending.click()
    assert r.current_index() == 1
    r.next.click()
    assert r.current_index() == 2
    r.value.setFocus()
    qtbot.keyClick(r.value, Qt.Key_Up)
    assert r.current_index() == 2 and r.value.value() == pytest.approx(0.31)
    grid.cells[4].click()
    qtbot.keyClick(r, Qt.Key_Right)
    assert r.current_index() == 5 and r.restore.isVisible() and r.exclude.isHidden()
    grid.heading.click()
    assert grid.area.isHidden()
    grid.heading.click()
    assert grid.area.isVisible()
    assert not w.dirty


def test_decisions_advance_and_return_to_queue(session):
    w, r = session, session.review
    assert r.approve.isEnabled() and not r.fix.isEnabled()
    r.value.setValue(0.11)
    assert not r.approve.isEnabled() and r.fix.isEnabled()
    r.value.setValue(0.1)
    r.approve.click()
    assert "F013 0.10 kg" in w.statusBar().currentMessage()
    assert r.states[1] == "승인" and r.picker.count() == 1 and r.current_index() == 3
    r.exclude.click()
    assert not r.pending and not r.only_pending.isChecked() and not r.next_pending.isEnabled()
    assert r.current_index() == 3 and r.restore.text() == "제외 취소" and r.restore.isVisible()
    assert not r.fix.isEnabled() and not w.analysis.sync.confirmed
    r.restore.click()
    assert r.states[3] == "확인 필요" and r.fix.isEnabled()
    r.value.setValue(0.47)
    r.fix.click()
    assert r.states[3] == "수정 승인" and r.pairs[3].approved_kg == 0.47
    r.unapprove.click()
    assert r.states[3] == "확인 필요" and r.pairs[3].corrected_kg == 0.47
    assert r.value.value() == 0.47 and not r.pairs[3].approved
    r.overview.cells[0].click()
    r.unapprove.click()
    r.approve_clear()
    assert r.states[0] == r.states[3] == "확인 필요"
    assert w.dirty and "저장 전" in r.save_state.text()
    assert w.save()
    assert "저장됨" in r.save_state.text()
    w.open_run(w.run.run_id, w.revision, w.movie)
    assert r.states[0] == r.states[3] == "확인 필요"


def test_change_photo_without_retiming_auto_approval(qtbot, session):
    w, r = session, session.review
    before = deepcopy(w.analysis)
    old_rev, pairs = w.revision, deepcopy(r.pairs)
    r.overview.cells[0].click()
    wait(qtbot, w)
    original = r.lcd.pixmap().toImage()
    r.frames[3].click()
    assert r.frames[3].isChecked() and not r.frames[2].isChecked()
    assert r.photo_frame() == 8 and r.lcd.pixmap().toImage() != original
    assert "사진 OCR 0.10 kg" in r.photo_label.text()
    assert w.analysis.sync.confirmed and w.analysis.edits == before.edits
    assert pairs == r.pairs and "자동 승인" in r.state.text()
    assert w.dirty and w.save()
    w.open_run(w.run.run_id, w.revision, w.movie)
    r.overview.cells[0].click()
    wait(qtbot, w)
    assert r.frames[3].isChecked() and r.photo_frame() == 8 and pairs == r.pairs
    assert w.store.load(w.run.run_id, old_rev) == before
    qtbot.keyClick(r, Qt.Key_Left, Qt.ShiftModifier)
    assert r.frames[2].isChecked() and r.lcd.pixmap().toImage() == original
    assert w.analysis == before
    qtbot.keyClick(r, Qt.Key_Right, Qt.ShiftModifier)
    assert w.analysis.photo_frames == {"F007": 8}
    r.locate.click()
    assert w.stack.currentIndex() == 1 and w.video.slider.value() == 7


def test_rapid_navigation_and_read_only(session, qtbot):
    w, r = session, session.review
    for i in (0, 1, 4, 6):
        r.overview.cells[i].click()
    assert not any(f.isEnabled() for f in r.frames)
    wait(qtbot, w)
    assert r.frames[2].text() == "F059" and r.frames[2].isChecked()
    assert not r.frames[3].isEnabled()
    w.run.status = "incomplete"
    r.refresh(0)
    wait(qtbot, w)
    assert not any(f.isEnabled() for f in r.frames)
    assert not r.unapprove.isEnabled() and not r.save.isEnabled()
    r.choose_photo(1)
    assert not w.dirty and not w.analysis.photo_frames


def test_overview_fits_full_run_and_reflows(qtbot, session):
    grid = session.review.overview
    pairs, states = session.review.pairs, session.review.states
    grid.populate((pairs * 12)[:81], (states * 12)[:81], {})
    grid.select(80)
    qtbot.waitUntil(grid.cells[-1].isVisible)
    qtbot.waitUntil(lambda: grid.area.verticalScrollBar().maximum() == 0)
    assert grid.area.viewport().rect().contains(grid.cells[-1].geometry())
    assert grid.cells[-1].width() >= 54
    grid.setFixedWidth(530)
    qtbot.waitUntil(lambda: grid.area.verticalScrollBar().maximum() > 0)
    qtbot.waitUntil(lambda: grid.area.verticalScrollBar().value() > 0, timeout=1500)
    assert grid.cells[-1].isChecked()
    grid.populate(pairs, states, {})
    grid.select(1)
    assert len(grid.cells) == 7 and grid.cells[1].isChecked()
