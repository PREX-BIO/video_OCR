"""Batch operations on disposable, isolated stores."""

from dataclasses import replace
from pathlib import Path

import pytest

from grip_analysis.domain import Analysis, Run
from grip_analysis.storage import CleanupError, read_json, write_json


@pytest.fixture
def recordings(store, condition):
    ids = ("one", "two", "three")
    for rid in ids:
        run = Run(condition, run_id=rid, name="같은 이름", status="complete", complete=True)
        raw = store.create(run)
        (raw / "adc.csv").write_text("index,elapsed_us,adc\n0,15,42\n")
        media = raw.parent / "media"
        media.mkdir()
        (media / "clip.mp4").write_bytes(rid.encode())
        store.save(rid, Analysis())
    return ids


def test_select_by_id_scan_sources_once_per_phase(store, recordings, monkeypatch):
    first, keep, last = recordings
    checks = []
    real_check = store._check_sources

    def checked(movies):
        checks.append(movies)
        return real_check(movies)

    monkeypatch.setattr(store, "_check_sources", checked)
    plans = store.deletion_plans([last, first])
    assert [p.run_id for p in plans] == [last, first]
    assert [p.clip_count for p in plans] == [1, 1]
    store.delete_many(plans)
    assert len(checks) == 2 and checks[0] == checks[1] and len(checks[0]) == 2
    assert [run.run_id for run in store.list_runs()] == [keep]
    assert store.samples(keep)[0].adc == 42 and store.revisions(keep) == ["r000001"]
    assert not list(store.root.glob(".deleting-*"))


def test_batch_rejects_empty_duplicate_version_and_tampered_plans(store, recordings):
    rid, other, _ = recordings
    for ids in [[], rid, [rid, rid], ["../" + rid], [rid, None]]:
        with pytest.raises(ValueError):
            store.deletion_plans(ids)
    a, b = store.deletion_plans([rid, other])
    for plans in [
        [],
        [a, a],
        [a, store.deletion_plan(other, ["r000001"])],
        [a, replace(b, size_bytes=0)],
    ]:
        with pytest.raises(ValueError):
            store.delete_many(plans)
    assert len(store.list_runs()) == 3


def test_changed_run_aborts_whole_batch_before_any_move(store, recordings, monkeypatch):
    plans = store.deletion_plans(recordings)
    store.rename_run(recordings[-1], "다른 이름")
    monkeypatch.setattr(Path, "rename", lambda *args: pytest.fail("unexpected move"))
    with pytest.raises(ValueError, match="변경"):
        store.delete_many(plans)
    assert len(store.list_runs()) == 3


def test_new_original_reference_blocks_every_removal(store, recordings):
    first, second, kept = recordings
    plans = store.deletion_plans([first, second])
    source = store.folder(second) / "media" / "clip.mp4"
    store.update(replace(store.run(kept), video=str(source)))
    with pytest.raises(ValueError, match="원본 영상"):
        store.delete_many(plans)
    assert len(store.list_runs()) == 3 and source.read_bytes() == second.encode()


def test_move_failure_rolls_back_the_entire_selection(store, recordings, monkeypatch):
    plans = store.deletion_plans(recordings)
    real_rename = Path.rename

    def blocked(path, destination):
        if path == store.folder(recordings[-1]):
            raise OSError("busy")
        return real_rename(path, destination)

    monkeypatch.setattr(Path, "rename", blocked)
    with pytest.raises(OSError, match="busy"):
        store.delete_many(plans)
    for rid in recordings:
        assert store.run(rid).name == "같은 이름"
        assert store.samples(rid)[0].adc == 42 and store.revisions(rid) == ["r000001"]
    assert not list(store.root.glob(".deleting-*"))


def test_batch_purge_failure_is_committed(store, recordings, monkeypatch):
    plans = store.deletion_plans(recordings)

    def busy(path):
        raise OSError("busy")

    monkeypatch.setattr("grip_analysis.storage.shutil.rmtree", busy)
    with pytest.raises(CleanupError):
        store.delete_many(plans)
    assert store.list_runs() == []
    (stage,) = store.root.glob(".deleting-*")
    assert {p.name for p in stage.iterdir()} == set(recordings)


def test_rename_legacy_record_changes_only_display_name(store, recordings):
    rid = recordings[0]
    folder = store.folder(rid)
    path = folder / "run.json"
    legacy = read_json(path)
    del legacy["name"], legacy["acquisition"]
    legacy["video"] = "original.MOV"
    write_json(path, legacy)
    assert store.run(rid).name == ""
    renamed = store.rename_run(rid, "  실험 A  /   왼손  ")
    assert renamed.name == "실험 A / 왼손"
    assert renamed == store.run(rid)
    assert read_json(path) == {**legacy, "name": renamed.name}
    assert store.rename_run(rid, "  ").name == ""
    assert store.samples(rid)[0].adc == 42 and store.revisions(rid) == ["r000001"]
    with pytest.raises(ValueError):
        store.rename_run(rid, "가" * 1000)
    assert store.run(rid).name == ""


def test_batch_and_rename_block_symlinked_record(store, recordings, tmp_path):
    plans = store.deletion_plans(recordings)
    rid = recordings[-1]
    folder = store.folder(rid)
    moved = folder.rename(tmp_path / "exterior")
    try:
        folder.symlink_to(moved, target_is_directory=True)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows 계정에 심볼릭 링크 생성 권한이 없습니다.")
        raise
    with pytest.raises(ValueError, match="링크"):
        store.delete_many(plans)
    with pytest.raises(ValueError, match="링크"):
        store.rename_run(rid, "변경 금지")
    assert read_json(moved / "run.json")["name"] == "같은 이름"
    assert store.folder(recordings[0]).is_dir()
