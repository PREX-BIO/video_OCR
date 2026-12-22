"""Stored models and isolated observations only. No model fitting or activation."""

from dataclasses import FrozenInstanceError, asdict, replace

import pytest

from grip_analysis.alignment import WINDOW_MS
from grip_analysis.domain import Run
from grip_analysis.single_compare import comparison, compatible_models
from grip_analysis.single_run import Curve, Point
from grip_analysis.storage import write_json


def save_model(store, condition, name="m1", day=1, **changes):
    snapshot = {
        "model_id": name,
        "training_id": f"training_{name}",
        "created": f"2026-01-{day:02d}T10:00:00+00:00",
        "conditions": asdict(condition),
        "settings": {"window_ms": WINDOW_MS, "feature": "median"},
        "model": {"kind": "linear", "low": 10, "high": 30, "x": [10, 30], "y": [1, 3]},
        **changes,
    }
    folder = store.models / name
    folder.mkdir()
    write_json(folder / "model.json", snapshot)
    return snapshot


@pytest.fixture
def curve():
    points = (
        Point("F001", 9, 0.5),
        Point("F002", 10, 0.75),
        Point("F003", 15, 1.25, "과변동"),
        Point("F004", 20, 2.5),
        Point("F005", 30, 3),
        Point("F006", 31, 4),
    )
    # The fitted curve deliberately differs from the observed peaks.
    return Curve(points, tuple(p for p in points if not p.reason), (9, 31), (0.5, 4), None)


def test_saved_models_filter_and_direct_comparison_guard(store, condition, curve):
    run = Run(condition)
    older = save_model(store, condition)
    recent = save_model(store, condition, "m2", day=5)
    invalid = [
        save_model(store, replace(condition, mount="other"), "other"),
        save_model(store, condition, "demo", synthetic=True),
        save_model(store, condition, "window", settings={"window_ms": 100, "feature": "median"}),
        save_model(
            store, condition, "feature", settings={"window_ms": WINDOW_MS, "feature": "mean"}
        ),
        save_model(store, condition, "invalid", model={}),
    ]
    (store.models / "bad").mkdir()
    (store.models / "bad" / "model.json").write_text("invalid")
    assert compatible_models(store, run) == [recent, older]
    for wrong in invalid:
        with pytest.raises(ValueError):
            comparison(store, run, curve, wrong)
    for target in (replace(run, synthetic=True), Run(None)):
        assert not compatible_models(store, target)
        with pytest.raises(ValueError):
            comparison(store, target, curve, older)


@pytest.mark.parametrize("kind", ["linear", "isotonic", "torch"])
def test_original_observations_only_and_no_extrapolation(store, condition, curve, kind):
    model = {"kind": kind, "low": 10, "high": 30}
    if kind == "torch":
        model.update(center=10, scale=10, layers=[[[[1]], [1]]])
    else:
        model.update(x=[10, 30], y=[1, 3])
    snapshot = save_model(store, condition, model=model)
    run = Run(condition)
    assert compatible_models(store, run) == [snapshot]
    result = comparison(store, run, curve, snapshot)
    assert (result.count, result.total) == (3, 5)
    assert (result.mae, result.max_error) == (0.25, 0.5)
    assert "이력 미확인" in result.provenance
    with pytest.raises(FrozenInstanceError):
        result.count = 0
    outside = replace(curve, used=(curve.points[0], curve.points[-1]))
    empty = comparison(store, run, outside, snapshot)
    assert (empty.count, empty.total) == (0, 2)
    assert empty.mae is empty.max_error is None
    assert store.model(snapshot["model_id"]) == snapshot
    assert not list(store.training.iterdir()) and not (store.root / "active.json").exists()


@pytest.mark.parametrize(
    "role,label",
    [("train", "학습"), ("validation", "검증"), ("test", "시험"), ("skipped", "미사용")],
)
def test_provenance_checks_run_across_revisions(store, condition, curve, role, label):
    run = Run(condition)
    snapshot = save_model(store, condition)
    folder = store.training / snapshot["training_id"]
    folder.mkdir()
    manifest = {
        "training_id": snapshot["training_id"],
        "model_id": snapshot["model_id"],
        "selection": [[run.run_id, "r000002"]],
        "groups": {},
        "split": {"train": ["other"], "validation": [], "test": []},
    }
    if role == "skipped":
        manifest["skipped"] = {run.run_id: "자료 부족"}
    else:
        manifest["split"][role].append(run.run_id)
        manifest["groups"][run.run_id] = {"revision": "r000002"}
    write_json(folder / "manifest.json", manifest)
    note = comparison(store, run, curve, snapshot).provenance
    assert label in note and "독립" not in note
    assert ("r000002" in note) == (role != "skipped")
    manifest["model_id"] = "other"
    write_json(folder / "manifest.json", manifest)
    assert "이력 미확인" in comparison(store, run, curve, snapshot).provenance
