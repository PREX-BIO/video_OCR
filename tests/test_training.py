import importlib.util
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from grip_analysis import training
from grip_analysis.demo import SimulatedPort, create_demo
from grip_analysis.domain import Analysis, Reading, Run, Sync
from grip_analysis.preview import estimate, live, predict
from grip_analysis.receiver import Receiver
from grip_analysis.storage import Store, read_csv, read_json
from grip_analysis.training import collect, rows, train


def fixture_run(store, condition, offset=0, points=5):
    # Private fake acquisition in pytest's tmp_path. Do not touch a real data root.
    run = Receiver(SimulatedPort(), None).acquire(store, condition)
    a = Analysis(Sync(2, 12, 100, video="test-only.mov"))
    for i in range(points):
        a.readings.append(Reading(100 + i, 3.1 + i, 0.5 + i * 0.3 + offset))
    a.readings.extend(
        [
            Reading(200, 8.1, 12.0, source="model"),
            Reading(201, 8.6, 17.0, source="interpolation"),
            Reading(202, 10.1, 0.4),
        ]
    )
    for r in a.readings:
        a.change(r.reading_id, "approve")
    a.sync.confirmed = True
    rev = store.save(run.run_id, a)
    return run.run_id, rev


def manifest(store, mid):
    model = store.model(mid)
    return read_json(store.training / model["training_id"] / "manifest.json")


def test_versions_and_disjoint_runs(store, condition):
    selected = [fixture_run(store, condition, i * 0.03) for i in range(5)]
    demo = create_demo(store)
    failed = Run(condition)
    store.create(failed)
    selected.extend([(failed.run_id, "r000001"), (demo.run_id, "r000001")])
    assert not list(store.training.iterdir())
    mid = train(store, selected)
    assert len(list(store.models.iterdir())) == 1
    assert len(list(store.training.iterdir())) == 1
    assert store.active()["model_id"] is None
    meta = manifest(store, mid)
    assert set(meta["skipped"]) == {failed.run_id, demo.run_id}
    parts = meta["split"]
    ids = parts["train"] + parts["test"] + parts["validation"]
    assert len(set(ids)) == len(ids) == 5
    for group in meta["groups"].values():
        # F103 has a falling ADC window. F200–202 are predictions or a lower display.
        assert group["excluded"] == 4
        assert [p["id"] for p in group["points"]] == ["F100", "F101", "F102", "F104"]
        assert all(p["kg"] < 2 for p in group["points"])
    metrics = read_json(store.models / mid / "metrics.json")
    assert metrics["status"] == "독립 평가" and metrics["test"]["coverage"] == 1
    assert metrics["winner"] in {"linear", "isotonic"}
    assert (store.models / mid / "calibration.csv").exists()
    store.activate(mid)
    run_id, rev = fixture_run(store, condition)
    original = store.load(run_id)
    old_preview = store.folder(run_id) / "analysis" / rev / "preview.csv"
    records = read_csv(old_preview)
    assert records[0]["model_id"] == mid and records[0]["source"] == "적용 모델"
    for i in range(3):
        original.change("F100", "correct", 0.45 + i * 0.01)
        store.save(run_id, original)
    assert len(list(store.training.iterdir())) == 1
    assert store.active()["model_id"] == mid
    second = train(store, selected)
    assert mid != second and store.active()["model_id"] == mid
    store.activate(second)
    assert store.run(run_id).model_id == mid and read_csv(old_preview) == records
    store.rollback()
    assert store.active()["model_id"] == mid and manifest(store, mid) == meta
    snap = store.model(mid)
    assert estimate(snap, condition, 642) is not None
    assert live(snap, condition, store.samples(run_id)[:253]) is not None
    assert estimate(snap, condition, 1023) is None
    other = replace(condition, mount="B")
    assert estimate(snap, other, 642) is None and store.pinned(other) is None
    store.activate(None)
    assert store.pinned(condition) is None


def test_no_leak_or_unconfirmed(store, condition):
    a, b = fixture_run(store, condition), fixture_run(store, condition)
    with pytest.raises(ValueError, match="하나"):
        train(store, [a, a, b])
    with pytest.raises(ValueError, match="조건"):
        train(store, [a, b, fixture_run(store, replace(condition, voltage="3 V"))])
    data = store.load(a[0])
    data.sync.lag_ms = None
    unknown = store.save(a[0], data)
    with pytest.raises(ValueError, match="자료 부족"):
        train(store, [(a[0], unknown), b])
    data.sync.lag_ms = 100
    data.sync.confirmed = False
    pending = store.save(a[0], data)
    with pytest.raises(ValueError, match="자료 부족"):
        train(store, [(a[0], pending), b])
    assert not list(store.models.iterdir())
    mid = train(store, [a, b])
    assert read_json(store.models / mid / "metrics.json")["status"] == "자료 부족"
    assert manifest(store, mid)["groups"][a[0]]["revision"] == a[1]


@pytest.mark.parametrize("missing", [True, False], ids=["moved", "incompatible-window"])
def test_reopen_keeps_saved_predictions(store, condition, qtbot, missing):
    from grip_analysis.app import Window
    from grip_analysis.storage import write_json

    mid = train(store, [fixture_run(store, condition), fixture_run(store, condition)])
    store.activate(mid)
    run_id, rev = fixture_run(store, condition)
    original = store.load_previews(run_id, rev)
    assert original[0].kg is not None and original[0].model_id == mid
    store.activate(None)
    model = store.models / mid / "model.json"
    if missing:
        model.rename(model.with_name("moved.json"))
    else:
        settings = read_json(model)
        settings["settings"]["window_ms"] = 100
        write_json(model, settings)
    w = Window(store.root)
    qtbot.addWidget(w)
    w.open_run(run_id, rev)
    qtbot.waitUntil(lambda: w.worker is None)
    assert w.review.predictions == original
    w.video.lag.setValue(200)
    w.goto(2)
    assert all(p.kg is None and p.model_id == mid for p in w.review.predictions)
    assert w.save() and store.load_previews(run_id, rev) == original
    assert w.close()


def test_equal_run_weight(store, condition):
    selected = [fixture_run(store, condition, points=n) for n in (3, 5)]
    groups, *_ = collect(store, selected)
    for key in groups:
        assert sum(w for x, y, w in rows(groups, [key])) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "failure", ["manifest.json", "metrics.json", "calibration.csv", "training", "calibrations"]
)
def test_failed_publication_preserves_previous_version(store, condition, monkeypatch, failure):
    selected = [fixture_run(store, condition) for _ in range(3)]
    active = train(store, selected)
    store.activate(active)
    before = manifest(store, active)
    training_dirs = [store.training / before["training_id"]]
    model_dirs = [store.models / active]
    write_json, rename = training.write_json, Path.rename

    def fail_write(path, data):
        write_json(path, data)
        if path.name == failure:
            raise OSError("쓰기 실패")

    def fail_sync(handle):
        assert list(store.training.iterdir()) == training_dirs
        assert list(store.models.iterdir()) == model_dirs
        raise OSError("쓰기 실패")

    def fail_rename(path, target):
        if target.parent.name == failure:
            raise OSError("쓰기 실패")
        return rename(path, target)

    monkeypatch.setattr(training, "write_json", fail_write)
    monkeypatch.setattr(Path, "rename", fail_rename)
    if failure == "calibration.csv":
        monkeypatch.setattr(training, "sync_file", fail_sync)
    with pytest.raises(OSError, match="쓰기 실패"):
        train(store, selected)
    assert not list(store.root.glob(".training-*"))
    assert list(store.training.iterdir()) == training_dirs
    assert list(store.models.iterdir()) == model_dirs
    assert store.pinned(condition) == active and manifest(store, active) == before


def test_ml_worker_failure_preserves_versions(store, condition, monkeypatch):
    selected = [fixture_run(store, condition) for _ in range(3)]

    def fail_worker(command, **kwargs):
        script = Path(training.__file__).with_name("ml_worker.py")
        assert command == [sys.executable, "-I", str(script)] and script.is_file()
        return subprocess.CompletedProcess(command, 1, stderr="worker failed")

    monkeypatch.setattr(training, "subprocess", SimpleNamespace(run=fail_worker))
    with pytest.raises(training.MLUnavailable, match="worker failed"):
        train(store, selected, ml=True)
    assert not list(store.training.iterdir()) and not list(store.models.iterdir())


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="ml 선택 환경 전용")
def test_ml_roundtrip(store, condition, monkeypatch):
    selected = [fixture_run(store, condition, i * 0.03) for i in range(4)]
    regular = train(store, selected)
    mid = train(store, selected, ml=True)
    assert manifest(store, regular)["split"] == manifest(store, mid)["split"]
    candidates = read_json(store.models / mid / "candidates.json")
    assert set(candidates) == {"linear", "torch", "isotonic"}
    assert predict(candidates["torch"], 642) == pytest.approx(1.7, abs=0.3)
    assert predict(candidates["torch"], 1000) is None
    score = read_json(store.models / mid / "metrics.json")["validation"]["torch"]
    assert score["mae"] < 0.3 and score["coverage"] == 1

    # Replay the saved network against deliberately poor baselines to exercise
    # activation even on platforms where a baseline wins the real comparison.
    def replay(kind, data, settings):
        if kind == "torch":
            return candidates[kind]
        return {**candidates[kind], "y": [0.0] * len(candidates[kind]["y"])}

    monkeypatch.setattr(training, "fit", replay)
    store.activate(regular)
    winner = train(store, selected, ml=True)
    store = Store(store.root)
    assert store.model(winner)["model"] == candidates["torch"]
    assert store.pinned(condition) == regular
    store.activate(winner)
    run_id, rev = fixture_run(store, condition)
    records = read_csv(store.folder(run_id) / "analysis" / rev / "preview.csv")
    row = next(r for r in records if r["reading_id"] == "F104")
    assert row["model_id"] == winner
    assert float(row["kg"]) == pytest.approx(predict(candidates["torch"], float(row["adc"])))
    store.rollback()
    assert store.pinned(condition) == regular and store.run(run_id).model_id == winner


@pytest.mark.parametrize("name", ["adc.csv", "serial.bin"])
def test_raw_change_blocks_training(store, condition, name):
    good, bad = fixture_run(store, condition), fixture_run(store, condition)
    raw = store.folder(bad[0]) / "raw" / name
    raw.write_bytes(raw.read_bytes().replace(b",642", b",641", 1))
    with pytest.raises(ValueError, match="자료 부족"):
        train(store, [good, bad])
    assert not list(store.models.iterdir())


@pytest.mark.parametrize(
    "ml",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                importlib.util.find_spec("torch") is None, reason="ml 선택 환경 전용"
            ),
        ),
    ],
)
def test_batch_button(qtbot, tmp_path, condition, ml):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QPushButton

    from grip_analysis.app import Window

    w = Window(tmp_path)
    qtbot.addWidget(w)
    for i in range(3):
        fixture_run(w.store, condition, i * 0.02)
    w.goto(3)
    w.show()
    qtbot.waitExposed(w)
    pane = w.training
    assert not pane.ml.isChecked()
    if ml:
        assert pane.ml.isEnabled()
        qtbot.mouseClick(pane.ml, Qt.LeftButton)
        assert pane.ml.isChecked()
    for i in range(3):
        pane.choices.topLevelItem(i).setCheckState(0, Qt.Checked)
    assert pane.versions.topLevelItemCount() == 0
    learn = next(b for b in pane.findChildren(QPushButton) if b.text() == "일괄 학습")
    qtbot.mouseClick(learn, Qt.LeftButton)
    qtbot.waitUntil(lambda: w.worker is None, timeout=60000)
    assert pane.versions.topLevelItemCount() == 1, w.statusBar().currentMessage()
    assert w.store.active()["model_id"] is None
    mid = pane.selected()
    candidates = read_json(w.store.models / mid / "candidates.json")
    assert ("torch" in candidates) == ml
    assert ("PyTorch" in pane.notes.text()) == ml
    pane.activate()
    assert mid and w.store.active()["model_id"] == mid
    assert "kg" in pane.answer.text()
    pane.undo()
    assert w.store.active()["model_id"] is None
    w.close()
