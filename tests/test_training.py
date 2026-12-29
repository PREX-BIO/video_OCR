import importlib.util
from dataclasses import replace
from pathlib import Path

import pytest

from grip_analysis import training
from grip_analysis.demo import SimulatedPort, create_demo
from grip_analysis.domain import Analysis, Reading, Run, Sync
from grip_analysis.preview import estimate, live, predict
from grip_analysis.receiver import Receiver
from grip_analysis.storage import Store, read_csv, read_json
from grip_analysis.training import collect, rows, train


def fixture_run(store, condition, offset=0, points=5, lag_ms=100):
    # Private fake acquisition in pytest's tmp_path. Do not touch a real data root.
    run = Receiver(SimulatedPort(), None).acquire(store, condition)
    a = Analysis(Sync(2, 12, lag_ms, video="test-only.mov"))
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


def test_inspect_saved_model_without_activation(store, condition, qtbot, monkeypatch, tmp_path):
    import csv

    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QFileDialog

    from grip_analysis.app import Window
    from grip_analysis.model_viewer import ModelViewer
    from grip_analysis.storage import write_json

    runs = [fixture_run(store, condition, 0.02 * i) for i in range(3)]
    older = train(store, runs, criterion="holdout")
    saved = manifest(store, older)
    for group in saved["groups"].values():
        for p in group["points"]:
            del p["time_ms"]
    write_json(store.training / saved["training_id"] / "manifest.json", saved)
    newer = train(store, runs)
    window = Window(store.root)
    qtbot.addWidget(window)
    window.goto(3)
    pane = window.training
    pane.batch_button.click()
    window.show()
    qtbot.waitExposed(window)
    v = pane.viewer
    items = {
        pane.versions.topLevelItem(i).data(0, Qt.UserRole): pane.versions.topLevelItem(i)
        for i in range(2)
    }
    pane.versions.setCurrentItem(items[newer])
    assert v.graph.isVisible() and v.result.mid == newer
    assert "교차검증" in v.metrics.text()
    pane.versions.setCurrentItem(items[older])
    assert v.result.mid == older and "독립 시험" in v.metrics.text()
    assert len(v.points) == 12 and len(v.graph.ax.collections) == 3
    assert {p["role"] for p in v.points} == {"train", "validation", "test"}
    v.graph.adc_chosen.emit(642)
    assert v.answer.text() == f"{predict(store.model(older)['model'], 642):.3f} kgf"
    v.direction.setCurrentIndex(1)
    v.kg.setValue(1)
    assert "ADC" in v.answer.text()
    v.kg.setValue(15)
    assert v.answer.text() == "범위 밖"
    v.adc_zoom.click()
    assert v.graph.ax.get_ylim()[1] < 1023
    v.reset.click()
    assert not v.adc_zoom.isChecked() and v.graph.ax.get_ylim() == (0, 1023)
    v.method.setCurrentIndex(1)
    assert v.kind != v.result.winner and not pane.apply_button.isEnabled()
    pane.apply_button.click()
    assert store.active()["model_id"] is None
    v.method.setCurrentIndex(0)
    assert pane.apply_button.isEnabled()
    v.mode.setCurrentIndex(1)
    assert v.timeline.isVisible() and len(v.series) == 500
    assert sum(p["observed"] is not None for p in v.series) == 4
    v.timeline.time_chosen.emit(3.0)
    assert v.position.value() == 150
    v.method.setCurrentIndex(1)
    assert v.position.value() == 150
    v.expand.click()
    dialog = QApplication.activeModalWidget()
    large = dialog.findChild(ModelViewer)
    assert large.position.value() == 150 and large.kind == v.kind
    dialog.accept()
    path = tmp_path / "sample.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(path), ""))
    v.save.click()
    with path.open(encoding="utf-8-sig") as handle:
        data = list(csv.DictReader(handle))
    assert len(data) == 500 and data[150]["model_id"] == older
    assert float(data[150]["seconds"]) == v.series[150]["time"]
    assert int(data[150]["raw_adc"]) == store.samples(v.run_box.currentData())[150].adc
    assert float(data[150]["predicted_kgf"]) == v.series[150]["predicted"]
    pane.versions.setCurrentItem(items[newer])
    assert v.graph.isVisible() and not v.series
    items[older].setSelected(True)
    assert v.result is None and v.empty.isVisible() and not v.save.isEnabled()
    assert store.active()["model_id"] is None


def test_versions_and_disjoint_runs(store, condition):
    selected = [fixture_run(store, condition, i * 0.03) for i in range(5)]
    demo = create_demo(store)
    failed = Run(condition)
    store.create(failed)
    selected.extend([(failed.run_id, "r000001"), (demo.run_id, "r000001")])
    assert not list(store.training.iterdir())
    mid = train(store, selected, criterion="holdout")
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
    assert metrics["winner"] in {"linear", "isotonic", "log"}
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
    groups, skipped, _ = collect(store, [(a[0], unknown), b])
    assert not skipped and groups[a[0]]["sync"]["lag_ms"] is None
    assert groups[a[0]]["applied_lag_ms"] == 0
    assert groups[b[0]]["applied_lag_ms"] == 100
    data.sync.lag_ms = 100
    data.sync.confirmed = False
    pending = store.save(a[0], data)
    with pytest.raises(ValueError, match="자료 부족"):
        train(store, [(a[0], pending), b])
    assert not list(store.models.iterdir())
    mid = train(store, [a, b], criterion="holdout")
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

    def fail_worker(datasets, settings, stop):
        assert len(datasets) == len(selected) + 1
        raise training.MLUnavailable("worker failed")

    monkeypatch.setattr(training, "fit_many", fail_worker)
    with pytest.raises(training.MLUnavailable, match="worker failed"):
        train(store, selected, ml=True)
    assert not list(store.training.iterdir()) and not list(store.models.iterdir())


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="ml 선택 환경 전용")
def test_ml_roundtrip(store, condition, monkeypatch):
    selected = [fixture_run(store, condition, i * 0.01, lag_ms=None) for i in range(15)]
    people = {rid: str(i // 3) for i, (rid, _) in enumerate(selected)}
    regular = train(store, selected, people=people)
    mid = train(store, selected, ml=True, people=people)
    assert manifest(store, regular)["split"] == manifest(store, mid)["split"]
    candidates = read_json(store.models / mid / "candidates.json")
    assert set(candidates) == {"linear", "torch", "isotonic", "log"}
    assert predict(candidates["torch"], 642) == pytest.approx(1.7, abs=0.3)
    assert predict(candidates["torch"], 1000) is None
    reports = read_json(store.models / mid / "metrics.json")["cross_validation"]
    for mode, count in [("loto", 15), ("lopo", 5)]:
        assert len(reports[mode]["folds"]) == count
        score = reports[mode]["scores"]["torch"]
        assert score["mae"] < 0.3 and score["coverage"] == 1

    # Replay the saved network against deliberately poor baselines to exercise
    # activation even on platforms where a baseline wins the real comparison.
    def replay(kind, data, settings):
        if kind == "log":
            return {**candidates[kind], "c": 1e-9}
        return {**candidates[kind], "y": [0.0] * len(candidates[kind]["y"])}

    monkeypatch.setattr(training, "fit", replay)
    monkeypatch.setattr(training, "fit_many", lambda sets, *_: [candidates["torch"]] * len(sets))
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


def test_unknown_lag_keeps_provenance_and_quality_checks(store, condition):
    a, b = fixture_run(store, condition), fixture_run(store, condition)
    data = store.load(a[0])
    data.sync.lag_ms = None
    unknown = store.save(a[0], data)
    data.sync.lag_ms = 0
    zero = store.save(a[0], data)
    original = store.load(a[0], unknown)
    before = store.revisions(a[0])
    mid = train(store, [(a[0], unknown), b])
    manifest_data = manifest(store, mid)
    groups, _, _ = collect(store, [(a[0], zero), b])
    used = manifest_data["groups"][a[0]]
    assert used["sync"]["lag_ms"] is None and used["applied_lag_ms"] == 0
    assert used["points"] == groups[a[0]]["points"] and used["excluded"] > 0
    assert groups[a[0]]["sync"]["lag_ms"] == 0
    assert read_json(store.models / mid / "metrics.json")["assumed_zero_lag"] == [a[0]]
    assert store.load(a[0], unknown) == original and store.revisions(a[0]) == before
    data.sync.t_off = None
    unaligned = store.save(a[0], data)
    with pytest.raises(ValueError, match="자료 부족"):
        train(store, [(a[0], unaligned), b])


def test_cancelled_validation_publishes_nothing(store, condition):
    selected = [fixture_run(store, condition) for _ in range(3)]
    messages = []
    with pytest.raises(InterruptedError, match="중단"):
        train(
            store,
            selected,
            progress=lambda *args: messages.append(args),
            stop=lambda: bool(messages),
        )
    assert not list(store.training.iterdir()) and not list(store.models.iterdir())


def test_person_workflow_and_reopen(qtbot, tmp_path, condition):
    from PySide6.QtCore import Qt

    from grip_analysis.app import Window
    from grip_analysis.validation_ui import ValidationDialog

    w = Window(tmp_path)
    qtbot.addWidget(w)
    for i in range(5):
        rid, _ = fixture_run(w.store, condition, 0.01 * i)
        w.store.rename_run(rid, f"참가자{i // 2}")
        analysis = w.store.load(rid)
        analysis.sync.lag_ms = None
        analysis.sync.confirmed = i < 4
        w.store.save(rid, analysis)
    w.goto(3)
    pane = w.training
    pane.batch_button.click()
    pane.select_ready.click()
    assert not pane.details_button.isEnabled()
    assert "미입력 4회" in pane.selection_note.text()
    pane.criterion.setCurrentIndex(pane.criterion.findData("lopo"))
    assert not pane.learn_button.isEnabled()
    pane.copy_names.click()
    assert "측정자 2명" in pane.selection_note.text()
    selected = [
        (item, editor) for item, _, editor in pane.items() if item.checkState(0) == Qt.Checked
    ]
    assert len(selected) == 4
    assert all("0 ms 가정" in item.text(3) for item, _ in selected)
    assert pane.learn_button.isEnabled()
    pane.learn_button.click()
    qtbot.waitUntil(lambda: w.worker is None, timeout=30000)
    mid = pane.selected()
    assert mid, w.statusBar().currentMessage()
    info = manifest(w.store, mid)
    assert len(info["groups"]) == 4
    assert set(info["people"].values()) == {"참가자0", "참가자1"}
    assert info["settings"]["criterion"] == "lopo"
    assert info["split"]["train"] == sorted(info["groups"])
    assert "0 ms 가정 4회" in pane.notes.text()
    assert w.store.active()["model_id"] is None
    pane.details_button.click()
    dialog = pane.findChild(ValidationDialog)
    assert dialog and dialog.summary.topLevelItemCount() == 6
    assert dialog.details.topLevelItemCount() == 2
    dialog.reject()
    pane.clear_checks.click()
    assert not pane.learn_button.isEnabled()
    assert w.close()
    reopened = Window(tmp_path)
    qtbot.addWidget(reopened)
    reopened.goto(3)
    pane = reopened.training
    for _, rid, editor in pane.items():
        assert editor.text() == info["people"].get(rid, "")
    assert pane.selected() == mid and pane.details_button.isEnabled()
    assert reopened.close()


def test_select_all_includes_pending_but_only_trains_confirmed(qtbot, store, condition):
    from PySide6.QtCore import Qt

    from grip_analysis.app import Window

    selected = [fixture_run(store, condition) for _ in range(3)]
    pending = selected[-1][0]
    a = store.load(pending)
    a.sync.confirmed = False
    saved = store.save(pending, a)
    store.create(Run(condition))
    w = Window(store.root)
    qtbot.addWidget(w)
    w.goto(3)
    p = w.training
    p.batch_button.click()
    p.select_all_runs.click()
    assert p.choices.topLevelItemCount() == 4
    assert sum(p.choices.topLevelItem(i).checkState(0) == Qt.Checked for i in range(4)) == 3
    assert "검토 필요 1회 보류" in p.selection_note.text()
    p.select_ready.click()
    assert {rid for item, rid, _ in p.items() if item.checkState(0) == Qt.Checked} == {
        rid for rid, _ in selected[:2]
    }
    p.clear_checks.click()
    assert all(item.checkState(0) == Qt.Unchecked for item, _, _ in p.items())
    p.select_all_runs.click()
    p.learn_button.click()
    qtbot.waitUntil(lambda: w.worker is None, timeout=30000)
    info = manifest(store, p.selected())
    assert info["skipped"].keys() == {pending}
    assert len(info["groups"]) == 2
    assert not store.load(pending, saved).sync.confirmed
    w.close()


def test_delete_model_ui_cancel_and_multi_select(qtbot, store, condition):
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtWidgets import QApplication, QLabel

    from grip_analysis.app import Window
    from grip_analysis.training_ui import DeleteModelsDialog

    selection = [fixture_run(store, condition) for _ in range(3)]
    keep, previous, active = [train(store, selection) for _ in range(3)]
    store.activate(previous)
    store.activate(active)
    rid, rev = fixture_run(store, condition)
    before = store.load_previews(rid, rev)
    assert before[0].model_id == active
    w = Window(store.root)
    qtbot.addWidget(w)
    w.goto(3)
    w.show()
    p = w.training
    p.batch_button.click()
    p.select_all_runs.click()
    assert p.selected() == active and p.delete_button.isEnabled()

    def respond(confirm):
        seen = []

        def interact():
            d = QApplication.activeModalWidget()
            try:
                assert isinstance(d, DeleteModelsDialog)
                assert d.cancel.isDefault() and not d.confirm.isDefault()
                assert active[:8] in d.targets.toPlainText()
                assert keep[:8] not in d.targets.toPlainText()
                warnings = " ".join(x.text() for x in d.findChildren(QLabel))
                assert "적용도 해제" in warnings and "저장된 예상값" in warnings
                if confirm:
                    assert previous[:8] in d.targets.toPlainText()
                    assert "되돌릴 수 없습니다" in warnings
                    d.confirm.click()
                else:
                    d.cancel.click()
                seen.append(True)
            finally:
                if d and d.isVisible():
                    d.reject()

        QTimer.singleShot(0, interact)
        p.delete_button.click()
        assert seen

    respond(False)
    assert store.active() == {"model_id": active, "previous": previous}
    assert p.versions.topLevelItemCount() == 3
    p.versions.topLevelItem(1).setSelected(True)
    assert p.selected() is None and p.delete_button.isEnabled()
    assert not p.apply_button.isEnabled() and not p.details_button.isEnabled()
    respond(True)
    assert p.versions.topLevelItemCount() == 1
    assert p.selected() == keep and p.apply_button.isEnabled()
    assert set(p.single.models) == {keep}
    assert store.active() == {"model_id": None, "previous": None}
    assert store.run(rid).model_id == active and store.load_previews(rid, rev) == before
    assert all(item.checkState(0) == Qt.Checked for item, _, _ in p.items())
    assert len(list(store.training.iterdir())) == 1
    assert w.close()
