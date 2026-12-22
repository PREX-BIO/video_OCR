"""Versioned, absolute-PTS review of the LED interval and its two margins."""

import json
from copy import deepcopy
from dataclasses import replace

import av
import numpy as np
import pytest

from grip_analysis.alignment import match
from grip_analysis.app import Window
from grip_analysis.auto_review import review_queue
from grip_analysis.batch_review import BatchReviewDialog
from grip_analysis.domain import Run, Sync, record_for
from grip_analysis.measurement import clip_path, import_measurement, open_recording
from grip_analysis.ocr import Observation, candidates
from grip_analysis.video import Movie, guide, thumbnails


def emit(*_):
    pass


def running():
    return False


@pytest.fixture
def measured(store, condition, clip):
    # Use a shortened simulated board window to exercise nonuniform PTS in the fixture.
    movie = Movie.open(clip)
    times = movie.times
    cfg = Sync(
        (times[14] + times[15]) / 2,
        (times[44] + times[45]) / 2,
        video=movie.path,
        roi_mode="fixed",
        lcd=[[40, 40], [400, 40], [400, 200], [40, 200]],
        led_source="manual",
    )
    run = Run(
        condition,
        status="complete",
        complete=True,
        count=26,
        led_us=round((cfg.t_off - cfg.t_on) * 1e6),
    )
    raw = store.create(run)
    (raw / "adc.csv").write_text(
        "index,elapsed_us,adc\n" + "".join(f"{i},{i * 20000 + 8},{i + 50}\n" for i in range(26))
    )
    return run, movie, cfg


def test_measured_window_uses_original_clock_and_reopens_without_source(store, measured, clip):
    run, movie, cfg = measured
    source = clip.read_bytes()
    rid = run.run_id
    rev = import_measurement(store, run, movie, cfg, emit, running)
    a = store.load(rid, rev)
    assert [row["frame"] for row in a.frames] == list(range(3, 57))
    assert [row["pts"] for row in a.frames] == movie.pts[3:57]
    assert [row["frame"] for row in a.frames if not row.get("margin")] == list(range(15, 45))
    assert all(15 <= r.frame < 45 and r.t_read == movie.times[r.frame] for r in a.readings)
    assert record_for(a.frames, 2) is None and record_for(a.frames, 57) is None
    for r in a.readings:
        evidence = json.loads(r.evidence)
        if "checked" in evidence:
            assert record_for(a.frames, evidence["checked"])["kg"] == r.kg
            assert 15 <= evidence["nearest"] < 45
    folder = store.folder(rid)
    path = clip_path(folder, a.sync.clip)
    with av.open(str(path)) as container:
        assert len(container.streams.video) == 1 and not container.streams.audio
        assert len(list(container.decode(video=0))) == 54
    assert clip.read_bytes() == source
    assert open_recording(folder, a, running).review is None
    original = match(run, store.samples(rid), a)
    a.sync.video = str(clip.with_name("not-here.mov"))
    fallback = open_recording(folder, a, running)
    assert fallback.first == 3 and fallback.pts == movie.pts[3:57]
    assert fallback.times == movie.times[3:57]
    assert fallback.at(15).shape == movie.at(15).shape
    assert set(thumbnails(fallback, a.sync, 15, a.frames)) == {-2, -1, 0, 1, 2}
    assert guide(fallback, a.sync, 15, record_for(a.frames, 15))[1] is not None
    assert match(run, store.samples(rid), a) == original
    with pytest.raises(ValueError):
        fallback.at(2)
    a.sync.t_on = movie.times[16]
    rev2 = import_measurement(store, run, fallback, a.sync, emit, running, previous=a)
    second = store.load(rid, rev2)
    assert second.sync.clip == a.sync.clip
    assert second.frames[0]["frame"] == 3 and all(r.frame >= 16 for r in second.readings)
    assert second.readings and not second.sync.confirmed
    assert open_recording(folder, second, running).first == 3
    assert store.load(rid, rev).sync.t_on == cfg.t_on


def test_ambiguous_light_does_not_save_full_movie_or_approve(store, measured):
    run, movie, cfg = measured
    rid = run.run_id
    rev = import_measurement(store, run, movie, Sync(), emit, running)
    a = store.load(rid, rev)
    assert not a.readings and not a.frames and not a.sync.clip and not a.edits
    assert a.sync.video == movie.path and not a.sync.aligned(run)
    assert not (store.folder(rid) / "media").exists()
    with pytest.raises(ValueError):
        import_measurement(
            store, run, movie, replace(cfg, t_off=cfg.t_on + 0.1), emit, running, previous=a
        )
    assert store.revisions(rid) == [rev]
    manual = replace(cfg, t_on=None, t_off=None, led=[[9, 8], [23, 24]])
    run.led_us = 820_000
    store.update(run)
    import_measurement(store, run, movie, manual, emit, running, previous=a)
    saved = store.load(rid)
    assert saved.sync.led_source == "roi" and saved.sync.clip
    assert saved.sync.t_on == pytest.approx(0.091)
    assert saved.sync.t_off == pytest.approx(0.911)


def test_cancel_during_encoding_leaves_no_clip_or_revision(store, measured):
    run, movie, cfg = measured
    cancelled = False

    def progress(stage, _):
        nonlocal cancelled
        if stage == "측정 영상 저장":
            cancelled = True

    with pytest.raises(InterruptedError):
        import_measurement(store, run, movie, cfg, progress, lambda: cancelled)
    assert not list(store.folder(run.run_id).rglob("*.mp4"))
    assert not store.revisions(run.run_id)


def test_queue_filtered_indices_and_manual_boundary(qtbot, store, measured):
    run, movie, cfg = measured
    rid = run.run_id
    rev = import_measurement(store, run, movie, cfg, emit, running)
    data = store.load(rid, rev)
    assert len(data.readings) >= 3
    data.edits.clear()
    for j, r in enumerate(data.readings):
        if j not in [1, 2]:
            data.change(r.reading_id, "auto_approve")
        else:
            data.readings[j] = replace(r, warning="잔상 의심")
    before = deepcopy(data)
    rev = store.save(rid, data)
    w = Window(store.root)

    def wait():
        qtbot.waitUntil(lambda: w.worker is None and w.viewer is None, timeout=10000)

    def close(x):
        wait()
        x.video.draft = None
        x.dirty = False

    qtbot.addWidget(w, before_close_func=close)
    w.show()
    w.open_run(rid, rev, movie)
    wait()
    review = w.review
    assert review.only_pending.isChecked() and review.picker.count() == 2
    assert review.current_index() == 1 and "잔상 의심" in review.reason.text()
    assert review.auto_count == len(data.readings) - 2
    assert len(review.chart.pending) == 2
    review.batch.click()
    wait()
    dialog = review.findChild(BatchReviewDialog)
    assert dialog and not dialog.selected()
    assert dialog.table.itemWidget(dialog.table.topLevelItem(0), 2).pixmap().height() == 50
    dialog.reject()
    review.step(1)
    assert review.current_index() == 2
    review.step(-1)
    assert review.current_index() == 1
    review.exclude.click()
    assert review.picker.count() == 1 and review.current_index() == 2
    assert review.pairs[0].approved and not review.pairs[1].approved
    assert review.pending == review_queue(run, w.samples, w.analysis)
    review.locate_frame()
    wait()
    v = w.video
    assert v.slider.value() == data.readings[2].frame
    assert v.slider.minimum() == 3 and v.slider.maximum() == 56
    v.full.click()
    assert v.slider.minimum() == 0 and v.slider.maximum() == 59
    v.full.click()
    v.jump_on.click()
    assert v.slider.value() == 15
    v.step(1)
    v.stamp(v.on)
    assert v.draft.t_on == pytest.approx((movie.times[15] + movie.times[16]) / 2)
    assert w.analysis.sync.t_on == cfg.t_on
    v.review()
    wait()
    assert w.revision != rev and w.analysis.sync.t_off == cfg.t_off
    assert w.analysis.frames[0]["frame"] == 3
    assert record_for(w.analysis.frames, 15)["margin"]
    assert w.analysis.sync.clip == before.sync.clip
    assert any(
        e.action == "exclude" and e.reading_id == data.readings[1].reading_id
        for e in w.analysis.edits
    )
    assert store.load(rid, rev) == before


def test_unchanged_warning_only_splits_if_lcd_strokes_actually_change():
    times = np.arange(50) / 60
    obs = [Observation(None, 0, [[0] * 7] * 4, [], warning="가림") for _ in times]
    assert len(candidates(times, obs, first_frame=100, check_gaps=True)[0]) == 1
    for o in obs[12:]:
        o.contrasts = [[0] * 7] * 3 + [[1, 1, 1, 0, 0, 0, 0]]
    rows, *_ = candidates(times, obs, first_frame=100, check_gaps=True)
    assert len(rows) == 2 and all(r.kg is None for r in rows)
    assert rows[0].frame >= 100 and rows[1].frame >= 112
