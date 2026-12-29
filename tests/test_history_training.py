"""Run history features on disposable, independent acquisition fixtures."""

import importlib.util

import numpy as np
import pytest

from grip_analysis import torch_batch, training
from grip_analysis.demo import SimulatedPort
from grip_analysis.domain import Analysis, Reading, Sync
from grip_analysis.model_results import reversals
from grip_analysis.preview import HISTORY_COUNT, predict, predict_at
from grip_analysis.receiver import Receiver
from grip_analysis.storage import read_csv, read_json


def recording(store, condition, offset=0, early_only=False):
    run = Receiver(SimulatedPort(), None).acquire(store, condition)
    a = Analysis(Sync(2, 12, 100, video="synthetic.mov"))
    # A clean early point with <15 samples. All other eligible peaks should remain.
    times = [2.26] if early_only else [2.26, 3.1, 4.1, 5.1, 6.1, 7.1]
    for i, t in enumerate(times):
        r = Reading(i + 1, t, 0.2 + 0.3 * i + offset)
        a.readings.append(r)
        a.change(r.reading_id, "approve")
    a.sync.confirmed = True
    return run.run_id, store.save(run.run_id, a)


def test_opt_in_input_and_per_run_history_boundary(store, condition):
    selection = [recording(store, condition) for _ in range(2)]
    early = recording(store, condition, early_only=True)
    with pytest.raises(ValueError, match="PyTorch"):
        training.train(store, selection, history=True)
    old, *_ = training.collect(store, selection)
    counts = {}
    groups, skipped, _ = training.collect(
        store, [*selection, early], history=True, history_excluded=counts
    )
    assert counts == {rid: 1 for rid, _ in [*selection, early]}
    assert "시계열" in skipped[early[0]]
    for rid, _ in selection:
        samples = store.samples(rid)
        assert "history" not in old[rid]["points"][0]
        assert old[rid]["points"][0]["time_ms"] == pytest.approx(160, abs=0.001)
        group = groups[rid]
        assert group["history_excluded"] == 1
        assert [p["id"] for p in group["points"]] == ["F002", "F003", "F004", "F006"]
        for point in group["points"]:
            prior = [s.adc for s in samples if s.elapsed_us <= point["time_ms"] * 1000]
            assert point["history"] == prior[-15:]


def mock_worker(payloads, stop):
    """A deterministic test predictor using only the normalized oldest sample."""
    results = []
    for p in payloads:
        x = np.asarray(p["x"])
        weights = np.zeros(x.shape[1])
        if len(weights) > 1:
            weights[1] = 1.0
        logits = x @ weights + 2.0
        heights = None
        if "cells" in p:
            cells = np.asarray(p["cells"])
            heights = np.linspace(0.2, 2.0, cells.shape[-1]).tolist()
            lower, upper = (cells @ heights).T
            reference = lower + (upper - lower) / (1 + np.exp(-logits))
        else:
            reference = logits.clip(0)
        results.append(
            {
                "layers": [[[weights.tolist()], [2.0]]],
                "torch_version": "fixture",
                "reference": reference.tolist(),
                "force_knots": heights,
            }
        )
    return results


def check_monotone(model):
    histories = [[0] * 15, [1023] * 15, list(range(300, 315)), list(range(314, 299, -1))]
    prev_max = 0
    for adc in np.arange(model["low"], model["high"] + 0.1, 0.5):
        values = [predict(model, adc, h) for h in histories]
        assert min(values) >= prev_max
        prev_max = max(values)


def test_monotone_fit_separate_per_fold_and_legacy_opt_out(monkeypatch):
    monkeypatch.setattr(torch_batch, "_worker", mock_worker)
    groups = {
        name: {
            "points": [
                {"adc": adc, "kg": kg, "history": [history] * 15}
                for adc, kg, history in [(100, 1, 100), (200, 3, 900), (mid, 2, 0), (400, 5, 500)]
            ]
        }
        for name, mid in [("a", 200.5), ("b", 210.5)]
    }
    settings = {"ml": {"epochs": 1}, "history_length": HISTORY_COUNT, "monotone": True}
    subsets = [("a",), ("b",), ("a", "b")]
    ordered = training.fit_sets(groups, subsets, settings, None, None)
    for subset, (models, _) in ordered.items():
        temporal = models["torch_history"]
        knots = temporal["ordered_curve"]["x"]
        assert (200.5 in knots) == ("a" in subset)
        assert (210.5 in knots) == ("b" in subset)
        check_monotone(temporal)
        assert predict(temporal, 200, [100] * 15) != predict(temporal, 200, [900] * 15)
        assert predict(temporal, 200, [900] * 15) <= predict(temporal, 200.25, [0] * 15)
        assert predict(temporal, 200.25, [900] * 15) <= predict(temporal, 200.5, [0] * 15)
        assert predict(temporal, 99, [500] * 15) is None and predict(temporal, 200) is None
        assert predict(temporal, 300, [0] * 15) > predict(temporal, 150, [900] * 15)
        for kind, model in models.items():
            if kind != "torch_history":
                points = [predict(model, x) for x in np.arange(100, 400.5, 0.5)]
                assert np.all(np.diff(points) >= 0)
    free = training.fit_sets(groups, [("a",)], {**settings, "monotone": False}, None, None)
    original = free[("a",)][0]["torch_history"]
    assert "ordered_curve" not in original
    assert predict(original, 200, [900] * 15) > predict(original, 200.5, [0] * 15)


def test_bad_ordered_head_is_rejected(monkeypatch):
    def broken(payloads, stop):
        data = mock_worker(payloads, stop)
        data[0]["force_knots"].reverse()
        return data

    monkeypatch.setattr(torch_batch, "_worker", broken)
    with pytest.raises(training.MLUnavailable, match="재현 검증"):
        torch_batch.fit_many(
            [[([adc] * 16, 1.0, 1.0) for adc in (100, 200)]],
            {"ml": {"epochs": 1}, "monotone": True},
        )


def test_order_applies_to_scalar_winner_without_max_hold(monkeypatch):
    def descending(payloads, stop):
        return [
            {
                "layers": [[[[-1.0]], [2.0]]],
                "torch_version": "fixture",
                "reference": [2 - x[0] for x in p["x"]],
            }
            for p in payloads
        ]

    monkeypatch.setattr(torch_batch, "_worker", descending)
    rows = [(100, 1, 1), (100.5, 2, 1), (101, 3, 1)]
    model = training.fit("torch", rows, {"ml": {"epochs": 1}, "monotone": True})
    assert [predict(model, a) for a in (100, 100.5, 101)] == pytest.approx([2, 2, 2])
    assert predict(model, 99) is None
    model = training.fit("linear", rows, {"monotone": True})
    assert [predict(model, a) for a in (100, 101, 100.5)] == [1, 3, 2]


def test_reversals_skip_trial_boundaries_gaps_and_unchanged_adc():
    rows = [
        {"run_id": rid, "adc": adc, "predicted": kg}
        for rid, adc, kg in (
            ("a", 100, 1),
            ("a", 100.5, 0.9),
            ("a", 101, 1.1),
            ("a", 101, 1),
            ("b", 102, 0.8),
            ("b", 103, None),
            ("b", 104, 0.2),
            ("b", 100, 0.1),
        )
    ]
    assert reversals(rows, "adc") == (1, 2)


def test_optional_history_in_batch_and_preview(store, condition, qtbot, monkeypatch, tmp_path):
    import csv

    from PySide6.QtWidgets import QFileDialog

    from grip_analysis import training_ui
    from grip_analysis.app import Window

    monkeypatch.setattr(training_ui, "find_spec", lambda _: True)
    monkeypatch.setattr(torch_batch, "_worker", mock_worker)
    for i in range(3):
        recording(store, condition, i * 0.02)
    window = Window(store.root)
    qtbot.addWidget(window)
    window.goto(3)
    pane = window.training
    pane.batch_button.click()
    window.show()
    qtbot.waitExposed(window)
    assert not pane.history.isChecked()
    pane.history.click()
    assert pane.ml.isChecked()
    assert pane.monotone.isChecked() and pane.monotone.isVisible()
    pane.ml.click()
    assert not pane.history.isChecked() and pane.monotone.isHidden()
    pane.history.click()
    pane.select_ready.click()
    pane.learn_button.click()
    qtbot.waitUntil(lambda: window.worker is None, timeout=10000)
    v = pane.viewer
    assert v.result, window.statusBar().currentMessage()
    assert v.result.snapshot["settings"]["history_length"] == HISTORY_COUNT
    assert v.result.snapshot["settings"]["monotone"]
    v.method.setCurrentIndex(v.method.findData("torch_history"))
    assert v.kind == "torch_history" and "16 →" in v.info.text()
    assert v.timeline.isVisible() and len(v.series) == 500
    assert not v.curve and not v.relation.isVisible()
    assert all(p["predicted"] is None for p in v.series[:14])
    v.position.setValue(0)
    assert "표본 부족" in v.readout.text()
    v.mode.setCurrentIndex(0)
    assert v.graph.isVisible() and not v.run_box.isVisible()
    assert "단조 제약 켬" in v.info.text() and "역전 0/9쌍" in v.info.text()
    assert len(v.points) == 12 and all(p["predicted"] is not None for p in v.points)
    v.graph.point_chosen.emit(2)
    assert v.position.value() == 2 and v.points[2]["id"] in v.readout.text()
    assert v.answer.text() == "—"
    path = tmp_path / "history.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(path), ""))
    v.save.click()
    with path.open(encoding="utf-8-sig") as handle:
        data = list(csv.DictReader(handle))
    assert len(data) == len(v.points)
    assert all(s["kind"] == "torch_history" and s["row_type"] == "peak" for s in data)
    assert float(data[2]["predicted_kgf"]) == v.points[2]["predicted"]
    assert store.active()["model_id"] is None
    pane.monotone.click()
    pane.learn_button.click()
    qtbot.waitUntil(lambda: window.worker is None, timeout=10000)
    assert not v.result.snapshot["settings"]["monotone"]
    v.method.setCurrentIndex(v.method.findData("torch_history"))
    assert "단조 제약 끔" in v.info.text()
    assert "ordered_curve" not in v.result.candidates["torch_history"]


def test_fold_scalers_and_matching_history_labels(monkeypatch):
    # Trials repeat the same ADC with two different histories. The two persons
    # each have both histories so their held-out targets can be predicted exactly.
    groups = {
        rid: {
            "points": [
                {"adc": a, "history": [marker] + [5] * 14, "kg": marker / 100} for a in [200, 300]
            ]
        }
        for rid, marker in [("a1", 100), ("a2", 300), ("b1", 100), ("b2", 300)]
    }
    original = torch_batch.fit_many
    calls = []

    def capture(datasets, settings, stop):
        models = original(datasets, settings, stop)
        calls.append(models)
        return models

    monkeypatch.setattr(torch_batch, "_worker", mock_worker)
    monkeypatch.setattr(training, "fit_many", capture)
    settings = {"criterion": "lopo", "ml": {"epochs": 1}, "history_length": HISTORY_COUNT}
    candidates, _, metrics = training.cross_validate(
        groups, {rid: rid[0] for rid in groups}, settings, None, None
    )
    assert len(calls) == 1 and len(calls[0]) == 2 * (4 + 2 + 1)
    # The first two models exclude a1, so the mean uses only 300, 100, 300.
    assert calls[0][1]["center"][1] == pytest.approx(700 / 3)
    model = candidates["torch_history"]
    assert model["center"] == [250.0, 200.0] + [5.0] * 14
    assert model["scale"] == [50.0, 100.0] + [1.0] * 14
    assert model["low"] == 200 and model["high"] == 300
    assert metrics["winner"] == "torch_history"
    report = metrics["cross_validation"]["lopo"]
    assert report["scores"]["torch_history"]["mae"] == 0
    assert report["scores"]["torch"]["mae"] == 1
    assert predict(model, 200) is None
    assert predict(model, 200, [100] + [5] * 14) == 1
    assert predict(model, 200, [300] + [5] * 14) == 3


def test_holdout_history_uses_same_points_and_has_no_static_column(store, condition, monkeypatch):
    monkeypatch.setattr(torch_batch, "_worker", mock_worker)
    selection = [recording(store, condition, i * 0.01) for i in range(4)]
    mid = training.train(store, selection, ml=True, criterion="holdout", history=True)
    snapshot = store.model(mid)
    manifest = read_json(store.training / snapshot["training_id"] / "manifest.json")
    folder = store.models / mid
    metrics = read_json(folder / "metrics.json")
    assert manifest["history_excluded"] == {rid: 1 for rid, _ in selection}
    assert metrics["history_excluded"] == 4
    assert metrics["validation"]["torch_history"]["evaluated"] == 4
    assert all(score["total"] == 4 for score in metrics["validation"].values())
    assert metrics["test"]["total"] == 4
    header = read_csv(folder / "calibration.csv")[0]
    assert "torch" in header and "torch_history" not in header
    assert store.active()["model_id"] is None


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="ml 선택 환경 전용")
def test_temporal_ml_roundtrip(store, condition, monkeypatch):
    selection = [recording(store, condition, i * 0.03) for i in range(4)]
    people = {rid: str(i // 2) for i, (rid, _) in enumerate(selection)}
    calls = []
    original = torch_batch._worker

    def worker(payloads, stop):
        calls.append(len(payloads))
        return original(payloads, stop)

    monkeypatch.setattr(torch_batch, "_worker", worker)
    mid = training.train(store, selection, ml=True, people=people, history=True)
    assert calls == [14]
    snapshot = store.model(mid)
    folder = store.models / mid
    candidates = read_json(folder / "candidates.json")
    report = read_json(folder / "metrics.json")["cross_validation"]
    model = candidates["torch_history"]
    assert len(model["layers"][0][0][0]) == 16
    assert snapshot["settings"]["monotone"]
    assert "ordered_curve" in model
    assert np.all(np.diff(model["ordered_curve"]["y"]) > 0)
    check_monotone(model)
    assert len(candidates["torch"]["layers"][0][0][0]) == 1
    for key in ("loto", "lopo"):
        scores = report[key]["scores"]
        assert scores["torch_history"]["evaluated"] == scores["torch"]["evaluated"] == 16
        assert scores["torch_history"]["mae"] < 0.3
    assert snapshot["settings"]["history_length"] == HISTORY_COUNT
    manifest = read_json(store.training / snapshot["training_id"] / "manifest.json")
    for rid, g in manifest["groups"].items():
        samples = store.samples(rid)
        for p in g["points"]:
            adc, kg = predict_at(model, samples, p["time_ms"])
            assert adc == p["adc"]
            assert kg == predict(model, p["adc"], p["history"])
