"""All removal exercises run in isolated, disposable stores."""

from dataclasses import replace
from pathlib import Path

import pytest

from grip_analysis.domain import Analysis, Run, Sync
from grip_analysis.storage import CleanupError, Store, path_size


@pytest.fixture
def recording(store, condition, tmp_path):
    source = tmp_path / "source.MOV"
    source.write_bytes(b"phone original")
    run = Run(condition, complete=True, status="complete")
    raw = store.create(run)
    (raw / "adc.csv").write_text("index,elapsed_us,adc\n0,20,171\n")
    folder = raw.parent
    media = folder / "media"
    media.mkdir()
    for key in ("first", "second", "unrelated"):
        (media / f"{key}.mp4").write_bytes(key.encode())
    for key, film in (("first", source), ("first", source), ("second", tmp_path / "another.MOV")):
        store.save(run.run_id, Analysis(Sync(video=str(film), clip=key)))
    return run.run_id


def test_delete_only_selected_snapshots_and_last_reference_to_shared_clip(store, recording):
    rid = recording
    folder = store.folder(rid)
    raw = store.samples(rid)
    media = folder / "media"
    a, b, c = store.revisions(rid)
    plan = store.deletion_plan(rid, [a])
    assert plan == store.deletion_plan(rid, a)
    assert plan.revisions == (a,) and plan.clip_count == 0
    assert plan.size_bytes == path_size(folder / "analysis" / a)
    store.delete(plan)
    assert store.revisions(rid) == [b, c]
    assert (media / "first.mp4").read_bytes() == b"first"
    assert store.load(rid, b).sync.clip == "first"
    assert store.load(rid).sync.clip == "second"

    plan = store.deletion_plan(rid, [c, b])
    assert plan.revisions == (b, c) and plan.clip_count == 2
    assert plan.size_bytes == path_size(folder / "analysis") + len(b"firstsecond")
    store.delete(plan)
    assert store.revisions(rid) == []
    assert store.run(rid).video is None and store.load(rid) == Analysis()
    assert store.samples(rid) == raw
    assert list(media.iterdir()) == [media / "unrelated.mp4"]
    assert Store(store.root).save(rid, Analysis()) == "r000004"


def test_rewind_video_and_never_reuse_deleted_revision_ids(store, recording, tmp_path):
    rid = recording
    a, b, c = store.revisions(rid)
    store.delete(store.deletion_plan(rid, [c]))
    assert store.revisions(rid) == [a, b]
    assert store.run(rid).video == str(tmp_path / "source.MOV")
    assert store.load(rid) == store.load(rid, b)
    assert not (store.folder(rid) / "media" / "second.mp4").exists()
    store.delete(store.deletion_plan(rid, [b]))
    assert Store(store.root).save(rid, store.load(rid)) == "r000004"
    assert store.revisions(rid) == [a, "r000004"]


def test_video_only_retains_its_source_after_last_analysis_removed(store):
    run = Run(None, status="video_only", video="phone.mov")
    store.create(run)
    rev = store.save(run.run_id, Analysis(Sync(video=run.video)))
    store.delete(store.deletion_plan(run.run_id, [rev]))
    assert store.load(run.run_id).sync.video == "phone.mov"


def test_entire_run_isolated_from_other_runs_models_and_original_files(store, recording, tmp_path):
    other = Run(None)
    store.create(other)
    folder = store.folder(recording)
    for path in (store.training / "manifest.json", store.models / "model.json"):
        path.write_text("{}")
    plan = store.deletion_plan(recording)
    assert plan.revisions is None and plan.clip_count == 3
    assert plan.size_bytes == path_size(folder)
    store.delete(plan)
    assert not folder.exists() and store.list_runs() == [other]
    assert (tmp_path / "source.MOV").read_bytes() == b"phone original"
    assert (store.training / "manifest.json").read_text() == "{}"
    assert (store.models / "model.json").read_text() == "{}"
    assert not list(store.root.glob(".deleting-*"))
    # An incomplete run with no versions can also be deleted explicitly.
    store.delete(store.deletion_plan(other.run_id))
    assert store.list_runs() == []


@pytest.mark.parametrize("names", [[], ["r000000"], ["../raw"], ["r000001", "missing"], [".."]])
def test_invalid_selection_never_falls_back_to_whole_run(store, recording, names):
    with pytest.raises(ValueError):
        store.deletion_plan(recording, names)
    with pytest.raises(ValueError):
        store.deletion_plan("../" + recording)
    assert len(store.revisions(recording)) == 3


@pytest.mark.parametrize("names", [None, ["r000001"]])
def test_confirmation_does_not_apply_to_changed_or_unrelated_data(store, recording, names):
    plan = store.deletion_plan(recording, names)
    with pytest.raises(ValueError):
        store.delete(replace(plan, size_bytes=0))
    store.save(recording, store.load(recording))
    with pytest.raises(ValueError, match="변경"):
        store.delete(plan)
    assert len(store.revisions(recording)) == 4


def test_no_follow_symlinks(store, recording, tmp_path):
    folder = store.folder(recording)
    link = folder / "analysis" / "r000003" / "other"
    try:
        link.symlink_to(tmp_path, target_is_directory=True)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows 계정에 심볼릭 링크 생성 권한이 없습니다.")
        raise
    assert path_size(link) == 0
    with pytest.raises(ValueError, match="링크"):
        store.deletion_plan(recording)
    with pytest.raises(ValueError, match="링크"):
        store.deletion_plan(recording, ["r000003"])
    link.unlink()


def test_no_clip_traversal(store, recording, tmp_path):
    rev = store.save(recording, Analysis(Sync(clip="../../../source")))
    with pytest.raises(ValueError):
        store.deletion_plan(recording, [rev])
    assert (tmp_path / "source.MOV").read_bytes() == b"phone original"


def test_another_run_may_use_a_local_clip_as_its_original(store, recording):
    original = store.folder(recording) / "media" / "second.mp4"
    other = Run(None, status="video_only", video=str(original))
    store.create(other)
    for revisions in (None, ["r000003"]):
        with pytest.raises(ValueError, match="원본 영상"):
            store.deletion_plan(recording, revisions)
    assert original.exists()


def test_staging_error_rolls_back_versions_clip_and_run_metadata(store, recording, monkeypatch):
    rid = recording
    original = store.run(rid)
    versions = store.revisions(rid)
    plan = store.deletion_plan(rid, versions)
    real_replace = Path.replace

    def fail_marker(self, target):
        if target == store.folder(rid) / ".last-revision.json":
            raise OSError("write failed")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_marker)
    with pytest.raises(OSError, match="write failed"):
        store.delete(plan)
    assert store.run(rid) == original
    assert store.revisions(rid) == versions
    assert (store.folder(rid) / "media" / "second.mp4").read_bytes() == b"second"
    assert not list(store.root.glob(".deleting-*"))


def test_purge_failure_reported_as_committed(store, recording, monkeypatch):
    plan = store.deletion_plan(recording, ["r000003"])

    def fail_cleanup(path):
        raise OSError("purge failed")

    monkeypatch.setattr("grip_analysis.storage.shutil.rmtree", fail_cleanup)
    with pytest.raises(CleanupError, match="정리"):
        store.delete(plan)
    assert store.revisions(recording) == ["r000001", "r000002"]
    assert len(list(store.root.glob(".deleting-*"))) == 1


def test_partial_move_failure_restores_only_moved_items(store, recording, monkeypatch):
    folder = store.folder(recording)
    revisions = store.revisions(recording)
    plan = store.deletion_plan(recording, revisions)
    real_rename = Path.rename

    def fail_after_first(self, target):
        if self == folder / "analysis" / revisions[1]:
            raise OSError("cannot move second version")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", fail_after_first)
    with pytest.raises(OSError, match="cannot move"):
        store.delete(plan)
    assert store.revisions(recording) == revisions
    assert not (folder / ".last-revision.json").exists()
    assert store.load(recording, revisions[0]).sync.clip == "first"
    assert not list(store.root.glob(".deleting-*"))
