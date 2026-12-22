from dataclasses import asdict
from unittest.mock import Mock

import pytest

from grip_analysis import receiver
from grip_analysis.demo import SimulatedPort
from grip_analysis.domain import Analysis, Sync
from grip_analysis.receiver import Receiver


def test_malformed_input_does_not_extend_begin_deadline(store, condition, monkeypatch):
    class NoisyPort(SimulatedPort):
        def write(self, command):
            self.data.extend(b"noise\n")
            return len(command)

    clock = Mock()
    clock.monotonic.side_effect = [0, 0.1, 3.1, 15.1]
    monkeypatch.setattr(receiver, "time", clock)
    run = Receiver(NoisyPort(), None).acquire(store, condition)
    assert clock.monotonic.call_count == 3
    assert run.readonly and "BEGIN 규격" in run.reason and "BEGIN 대기 시간 초과" in run.reason
    assert (store.folder(run.run_id) / "raw" / "serial.bin.partial").read_bytes() == b"noise\n"


def test_replace_video_keeps_original_revision_and_adc(store, condition):
    run = Receiver(SimulatedPort(), None).acquire(store, condition)
    original = store.samples(run.run_id)
    first = store.save(run.run_id, Analysis(Sync(video="original.mov")))
    store.save(run.run_id, Analysis(Sync(video="replacement.mp4")))
    assert store.run(run.run_id).video == store.load(run.run_id).sync.video == "replacement.mp4"
    assert store.load(run.run_id, first).sync.video == "original.mov"
    assert store.samples(run.run_id) == original


@pytest.mark.parametrize("model_id", [None, "first"])
def test_capture_keeps_preview_model_if_active_selection_changes(
    qtbot, tmp_path, monkeypatch, condition, model_id
):
    from grip_analysis.app import Window

    class Board(SimulatedPort):
        def close(self):
            pass

    window = Window(tmp_path)
    qtbot.addWidget(window)
    capture = window.capture
    capture.connected(Receiver(Board(), None))
    for field, value in zip(capture.fields, asdict(condition).values(), strict=True):
        field.setText(value)
    pinned = Mock(side_effect=[model_id, "second"])
    monkeypatch.setattr(window.store, "pinned", pinned)
    snapshot = {
        "model_id": "first",
        "conditions": asdict(condition),
        "settings": {"window_ms": 50},
        "model": {"kind": "linear", "low": 0, "high": 1023, "x": [0, 1023], "y": [0, 5]},
    }
    monkeypatch.setattr(window.store, "model", lambda _: snapshot)
    capture.measure()
    capture.deadline -= 3
    capture.countdown()
    qtbot.waitUntil(lambda: window.worker is None)
    pinned.assert_called_once_with(condition)
    assert capture.snapshot == (snapshot if model_id else None)
    assert window.run.complete and window.run.model_id == model_id
    assert window.close()


def test_direct_capture_resolves_model_only_for_measurements(store, condition, monkeypatch):
    pinned = Mock(return_value="selected")
    monkeypatch.setattr(store, "pinned", pinned)
    rx = Receiver(SimulatedPort(), None)
    assert rx.acquire(store, condition).model_id == "selected"
    assert rx.acquire(store, condition, synthetic=True).model_id is None
    pinned.assert_called_once_with(condition)
