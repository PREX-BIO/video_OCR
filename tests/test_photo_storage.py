"""Representative LCD photos are independent of readings and decisions."""

from copy import deepcopy

import numpy as np
import pytest

from grip_analysis.alignment import match
from grip_analysis.demo import SimulatedPort
from grip_analysis.domain import Analysis, Reading, Sync
from grip_analysis.receiver import Receiver
from grip_analysis.video import Movie, reanalyze, review_crops, thumbnails


def analysis_with_photos():
    data = Analysis(
        Sync(1, 11, 25, video="phone.mov"),
        [Reading(201, 3.35, 3.12), Reading(205, 3.42, 3.18)],
        frames=[{"frame": i, "pts": i * 10} for i in range(200, 208)],
    )
    data.change("F201", "auto_approve")
    data.change("F205", "correct", 3.19)
    data.sync.confirmed = True
    return data


def test_photos_persist_per_revision_without_changing_evidence_or_approvals(store, condition):
    run = Receiver(SimulatedPort(), None).acquire(store, condition)
    rid = run.run_id
    data = analysis_with_photos()
    original = deepcopy(data)
    initial = store.save(rid, data)
    root = store.folder(rid) / "analysis"
    assert not (root / initial / "photo_frames.json").exists()
    assert data.set_photo("F201", 203)
    assert not data.set_photo("F201", 203)
    assert data.set_photo("F205", 203)
    updated = store.save(rid, data)
    assert store.load(rid, initial) == original
    loaded = store.load(rid, updated)
    assert loaded.photo_frames == {"F201": 203, "F205": 203}
    assert loaded.sync.confirmed
    assert loaded == data
    assert match(run, store.samples(rid), loaded) == match(run, store.samples(rid), original)
    for path in (root / initial).iterdir():
        assert path.read_bytes() == (root / updated / path.name).read_bytes()
    assert loaded.set_photo("F201", 201)
    assert not loaded.set_photo("F201", 201)
    assert loaded.set_photo("F205", 205)
    reset = store.save(rid, loaded)
    assert store.load(rid, reset) == original
    assert store.load(rid, updated) == data


@pytest.mark.parametrize(
    "key,frame",
    [
        ("missing", 201),
        ("F201", True),
        ("F201", "202"),
        ("F201", 202.0),
        ("F201", 204),
        ("F201", 199),  # Outside the retained interval
        ("F205", 202),
        ("F201", None),
    ],
)
def test_invalid_photo_cannot_change_prior_selection(key, frame):
    data = analysis_with_photos()
    data.set_photo("F201", 202)
    before = deepcopy(data)
    with pytest.raises(ValueError):
        data.set_photo(key, frame)
    assert data == before


def test_photo_with_no_frame_records():
    data = Analysis(readings=[Reading(0, 0, 0)])
    with pytest.raises(ValueError):
        data.set_photo("F000", -1)
    with pytest.raises(ValueError):
        data.set_photo("F000", True)
    assert data.set_photo("F000", 1)


@pytest.mark.parametrize("change", ["same", "trim", "time", "missing", "other"])
def test_reanalysis_retains_only_matching_photo_frames(monkeypatch, change):
    old = analysis_with_photos()
    old.set_photo("F201", 200)
    old.set_photo("F205", 207)
    before = deepcopy(old)
    new = analysis_with_photos()
    new.edits.clear()
    expected = {"F205": 207}
    if change == "same":
        expected["F201"] = 200
    elif change == "trim":
        new.frames.pop(0)
    elif change == "time":
        new.frames[0]["pts"] += 1
    elif change == "missing":
        new.readings.pop(0)
    else:
        new.sync.video = "different.mov"
        expected.clear()
    monkeypatch.setattr("grip_analysis.video.analyze", lambda *args, **kwargs: new)
    result = reanalyze(None, new.sync, old, None, None)
    assert result.photo_frames == expected
    if change == "missing":
        assert [r.frame for r in result.readings] == [205]
    assert old == before


@pytest.mark.parametrize("offset", [0, 350])
def test_batch_photos_use_chosen_images_under_original_keys(clip, offset):
    movie = Movie.open(clip)
    if offset:
        movie = Movie("source.mov", movie.pts, movie.times, offset, movie)
    first = offset + 7
    second = offset + 9
    lcd = [[40, 40], [400, 40], [400, 200], [40, 200]]
    data = Analysis(
        Sync(video=movie.path),
        [Reading(first, movie.times[7], 0), Reading(second, movie.times[9], 0.10)],
        frames=[{"frame": i + offset, "lcd": lcd} for i in range(5, 12)],
    )
    for reading in data.readings:
        data.set_photo(reading.reading_id, offset + 8)
    crops = review_crops(movie, data, [first, second], lambda: False)
    strip = thumbnails(movie, data.sync, first, data.frames)
    assert set(crops) == {first, second}
    assert not np.array_equal(strip[0], strip[1])
    assert np.array_equal(crops[first], strip[1])
    assert np.array_equal(crops[second], strip[1])
    # Keep the chosen image visible even if this neighbour lost its LCD tracking.
    data.frames[3]["lcd"] = []
    fallback = review_crops(movie, data, [first], lambda: False)
    assert fallback[first].shape[1] / fallback[first].shape[0] == pytest.approx(440 / 240, abs=0.01)
