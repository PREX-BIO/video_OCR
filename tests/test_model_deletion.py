"""Delete synthetic model snapshots in disposable stores only."""

from dataclasses import asdict, replace
from pathlib import Path

import pytest

from grip_analysis.alignment import match
from grip_analysis.domain import Analysis, Reading, Run, Sync
from grip_analysis.preview import previews
from grip_analysis.storage import CleanupError, path_size, write_json


def save_model(store, condition, mid, tid):
    folder = store.models / mid
    training = store.training / tid
    folder.mkdir()
    training.mkdir()
    ids = {"model_id": mid, "training_id": tid}
    model = {"kind": "linear", "low": 10, "high": 30, "x": [10, 30], "y": [1, 3]}
    write_json(
        folder / "model.json",
        {**ids, "settings": {"window_ms": 50}, "conditions": asdict(condition), "model": model},
    )
    write_json(folder / "candidates.json", {"linear": model})
    write_json(folder / "metrics.json", {"winner": "linear"})
    (folder / "calibration.csv").write_text("adc,linear\n10,1.0\n")
    write_json(training / "manifest.json", ids)
    return folder, training


@pytest.fixture
def models(store, condition):
    return {key: save_model(store, condition, key, "t_" + key) for key in ("one", "two", "three")}


def test_remove_linked_models_keeps_existing_measurement_and_previews(store, models, condition):
    store.activate("two")
    store.activate("one")
    run = Run(condition, status="complete", complete=True, model_id="one", led_us=10_000_000)
    raw = store.create(run)
    (raw / "adc.csv").write_text(
        "index,elapsed_us,adc\n" + "".join(f"{i},{i * 20000},{10 + i}\n" for i in range(12))
    )
    a = Analysis(Sync(0, 10, 0), [Reading(8, 0.1, 1.7)])
    a.change("F008", "approve")
    rev = store.save(run.run_id, a)
    original = store.load_previews(run.run_id, rev)
    assert original[0].kg == 1.5
    before = {p: p.read_bytes() for p in store.runs.rglob("*") if p.is_file()}
    plan = store.model_deletion_plan(["two", "one"])
    assert plan.model_ids == ("two", "one")
    assert plan.pinned_count == 1 and plan.training_count == 2
    assert plan.active_id == "one" and plan.previous_id == "two"
    assert plan.size_bytes == sum(path_size(p) for mid in plan.model_ids for p in models[mid])
    store.delete_models(plan)
    assert list(store.models.iterdir()) == [models["three"][0]]
    assert list(store.training.iterdir()) == [models["three"][1]]
    assert store.active() == {"model_id": None, "previous": None}
    assert store.pinned(condition) is None
    assert before == {p: p.read_bytes() for p in store.runs.rglob("*") if p.is_file()}
    pairs = match(run, store.samples(run.run_id), store.load(run.run_id))
    assert previews(store, run, pairs, rev) == original
    assert previews(store, run, pairs)[0].kg is None


@pytest.mark.parametrize(
    "target, active, previous",
    [("one", None, "two"), ("two", "one", None), ("three", "one", "two")],
)
def test_clear_only_removed_references(store, models, target, active, previous):
    store.activate("two")
    store.activate("one")
    store.delete_models(store.model_deletion_plan(target))
    assert store.active() == {"model_id": active, "previous": previous}
    assert all(not p.exists() for p in models[target])
    store.rollback()
    assert store.active()["model_id"] == previous


def test_overlapping_id_namespaces_do_not_collide_in_staging(store, condition):
    folders = save_model(store, condition, "identical", "identical")
    store.delete_models(store.model_deletion_plan(["identical"]))
    assert not any(p.exists() for p in folders)
    assert not (store.root / "active.json").exists()


def test_invalid_selection_and_plan(store, models):
    for ids in [[], ["one", "one"], [".."], [None], ["absent"]]:
        with pytest.raises(ValueError):
            store.model_deletion_plan(ids)
    plan = store.model_deletion_plan(["one"])
    with pytest.raises(ValueError):
        store.delete_models(replace(plan, size_bytes=0))
    assert all(p.exists() for p in models["one"])


@pytest.mark.parametrize(
    "change", ["activation", "files", "new_pin", "extra", "manifest", "shared"]
)
def test_recheck_before_moving_any_target(store, condition, models, change):
    plan = store.model_deletion_plan(["one", "two"])
    model, training = models["two"]
    if change == "activation":
        store.activate("two")
    elif change == "files":
        write_json(model / "metrics.json", {"winner": "other"})
    elif change == "new_pin":
        store.create(Run(condition, model_id="two"))
    elif change == "extra":
        (training / "notes.txt").write_text("keep")
    elif change == "manifest":
        write_json(training / "manifest.json", {"model_id": "one", "training_id": "t_two"})
    elif change == "shared":
        write_json(models["three"][0] / "model.json", {"model_id": "three", "training_id": "t_two"})
    with pytest.raises(ValueError):
        store.delete_models(plan)
    assert all(p.exists() for pair in models.values() for p in pair)
    assert not list(store.root.glob(".deleting-*"))


@pytest.mark.parametrize("target", ["folder", "manifest", "active", "artifact"])
def test_no_links(store, tmp_path, models, target):
    store.activate("one")
    folder, training = models["one"]
    path = {
        "folder": folder,
        "manifest": training / "manifest.json",
        "active": store.root / "active.json",
        "artifact": folder / "calibration.csv",
    }[target]
    other = path.rename(tmp_path / "external")
    try:
        path.symlink_to(other, target_is_directory=other.is_dir())
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows 계정에 심볼릭 링크 생성 권한이 없습니다.")
        raise
    with pytest.raises(ValueError, match="링크"):
        store.model_deletion_plan(["one"])
    assert other.exists() and path.is_symlink()


def test_late_failure_restores_both_trees_and_active(store, models, monkeypatch):
    store.activate("one")
    original = {p: p.read_bytes() for p in store.root.rglob("*") if p.is_file()}
    plan = store.model_deletion_plan(["one", "two"])
    real_replace = Path.replace

    def fail(self, dest):
        if self.name == "active.json.new" and dest == store.root / "active.json":
            raise OSError("locked")
        return real_replace(self, dest)

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError, match="locked"):
        store.delete_models(plan)
    assert original == {p: p.read_bytes() for p in store.root.rglob("*") if p.is_file()}
    assert not list(store.root.glob(".deleting-*"))


def test_cleanup_failure_is_committed(store, models, monkeypatch):
    store.activate("one")
    plan = store.model_deletion_plan(["one"])

    def fail(path):
        raise OSError("locked")

    monkeypatch.setattr("grip_analysis.storage.shutil.rmtree", fail)
    with pytest.raises(CleanupError):
        store.delete_models(plan)
    assert not any(p.exists() for p in models["one"])
    assert store.active()["model_id"] is None
