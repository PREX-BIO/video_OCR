"""Run names are local metadata and have no effect on the board or matching."""

from dataclasses import asdict

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QInputMethodEvent
from PySide6.QtWidgets import QApplication

from grip_analysis.app import Window
from grip_analysis.demo import SimulatedPort
from grip_analysis.domain import RUN_NAME_LIMIT, Analysis, Sync, normalize_run_name
from grip_analysis.receiver import Receiver
from grip_analysis.storage import read_json, write_json
from grip_analysis.widgets import RunNameEdit


def compose(edit, preedit, commit=""):
    event = QInputMethodEvent(preedit, [])
    event.setCommitString(commit)
    QApplication.sendEvent(edit, event)


def test_pending_korean_name_survives_start_and_reopen(qtbot, tmp_path, condition):
    class Board(SimulatedPort):
        def close(self):
            pass

    window = Window(tmp_path)
    qtbot.addWidget(window)
    window.show()
    qtbot.waitExposed(window)
    capture = window.capture
    capture.connected(Receiver(Board(), None))
    for field, value in zip(capture.fields, asdict(condition).values(), strict=True):
        field.setText(value)
    name = capture.run_name
    records = []
    for initial, position, pending, expected in [
        ("", 0, "한", "한"),
        ("손 1차", 0, "왼", "왼손 1차"),
        ("오른", 2, "손", "오른손"),
        ("", 0, "", ""),
    ]:
        window.goto(0)
        name.setFocus()
        name.setText(initial)
        name.setCursorPosition(position)
        compose(name, pending)
        assert name.text() == initial
        if initial:
            qtbot.mouseClick(capture.start, Qt.LeftButton)
        else:
            capture.start.click()
        assert name.text() == expected
        # Even if the editor changes while locked, the worker uses the name at start.
        name.clear()
        capture.deadline -= 3
        capture.countdown()
        qtbot.waitUntil(lambda: window.worker is None)
        assert window.run.complete and window.run.name == expected
        rid = window.run.run_id
        assert read_json(window.store.folder(rid) / "run.json")["name"] == expected
        records.append((rid, expected))
    for rid, expected in records:
        window.open_run(rid)
        assert window.run.name == expected
    assert window.close()


def test_korean_input_combined_commit_cancel_clear_and_focus_change(qtbot):
    edit = RunNameEdit("이전 이름")
    qtbot.addWidget(edit)
    edit.show()
    qtbot.waitExposed(edit)
    edit.setFocus()
    qtbot.waitUntil(edit.hasFocus)
    edit.selectAll()
    compose(edit, "오")
    compose(edit, "른", "오")
    compose(edit, "손", "른")
    edit.clearFocus()
    assert edit.text() == "오른손"
    assert edit.committed_text() == "오른손"
    compose(edit, "김")
    compose(edit, "")
    assert edit.committed_text() == "오른손"
    edit.clear()
    compose(edit, "한")
    edit.clear()
    assert edit.committed_text() == ""


def test_native_ime_commit_does_not_duplicate_syllable(qtbot, monkeypatch):
    edit = RunNameEdit("왼")
    qtbot.addWidget(edit)
    edit.show()
    qtbot.waitExposed(edit)
    edit.setFocus()
    qtbot.waitUntil(edit.hasFocus)
    edit.deselect()
    edit.setCursorPosition(1)
    compose(edit, "손")
    ime = QApplication.inputMethod()
    monkeypatch.setattr(ime, "commit", lambda: compose(edit, "", "손"))
    assert edit.committed_text() == "왼손"
    assert edit.committed_text() == "왼손"


def test_duplicate_names_keep_independent_ids_and_measurement_conditions(store, condition):
    class Board(SimulatedPort):
        def write(self, command):
            self.command = command
            return super().write(command)

    board = Board()
    receiver = Receiver(board, None)
    first = receiver.acquire(store, condition, name="  오른손\t/ 1차  ")
    other = receiver.acquire(store, condition, name="오른손 / 1차")
    assert first.complete and other.complete and first.run_id != other.run_id
    assert first.name == other.name == "오른손 / 1차"
    assert board.command == f"S,{other.transfer_id}\n".encode()
    assert store.samples(first.run_id) == store.samples(other.run_id)
    store.save(first.run_id, Analysis(Sync(video="sample.mov")))
    saved = store.run(first.run_id)
    assert saved.name == first.name and saved.conditions == condition
    assert store.folder(first.run_id).name == first.run_id
    assert saved.training_candidate


def test_unnamed_and_legacy_recordings(store, condition):
    run = Receiver(SimulatedPort(), None).acquire(store, condition, name="   ")
    assert run.name == ""
    path = store.folder(run.run_id) / "run.json"
    data = read_json(path)
    del data["name"]
    write_json(path, data)
    assert store.list_runs() == [run]
    assert "name" not in read_json(path)


def test_long_name_rejected_before_start(store, condition):
    board = SimulatedPort()
    assert normalize_run_name("한" * RUN_NAME_LIMIT) == "한" * RUN_NAME_LIMIT
    with pytest.raises(ValueError, match="회차 이름"):
        Receiver(board, None).acquire(store, condition, name="한" * (RUN_NAME_LIMIT + 1))
    assert not board.data and not store.list_runs()


def test_interrupted_acquisition_keeps_name(store, condition):
    run = Receiver(SimulatedPort(), None).acquire(
        store, condition, cancelled=lambda: True, name="취소된 측정"
    )
    assert not run.complete
    assert store.run(run.run_id).name == "취소된 측정"


def test_name_retained_after_countdown_cancel_and_cleared_for_next_recording(
    qtbot, tmp_path, condition
):
    class Board(SimulatedPort):
        def close(self):
            pass

    window = Window(tmp_path)
    qtbot.addWidget(window)
    capture = window.capture
    capture.connected(Receiver(Board(), None))
    for field, value in zip(capture.fields, asdict(condition).values(), strict=True):
        field.setText(value)
    name = capture.run_name
    assert name.maxLength() == RUN_NAME_LIMIT
    name.setText("왼손  2차")
    capture.start.click()
    assert not name.isEnabled()
    capture.cancel.click()
    assert name.isEnabled() and name.text() == "왼손  2차"
    assert not window.store.list_runs()
    for expected in ("왼손 2차", ""):
        window.goto(0)
        capture.start.click()
        capture.deadline -= 3
        capture.countdown()
        qtbot.waitUntil(lambda: window.worker is None)
        assert window.run.complete and window.run.name == expected
        assert window.run.conditions == condition
        assert not name.text()
    assert window.close()
