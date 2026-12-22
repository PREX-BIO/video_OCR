import pytest

from grip_analysis.alignment import match
from grip_analysis.domain import Analysis, Reading, Run, Sample, Sync
from grip_analysis.video import Movie, analyze, reanalyze


def test_reanalysis_rejects_short_reflection(clip):
    movie = Movie.open(clip)
    cfg = Sync(led=[[9, 8], [23, 24]])
    first = analyze(movie, cfg, led_us=10_000_000)
    assert first.sync.t_on is first.sync.t_off is None
    again = reanalyze(movie, first.sync, first, lambda *_: None, lambda: False, led_us=10_000_000)
    assert again.sync.t_on is again.sync.t_off is None


@pytest.mark.parametrize(
    "start,end,duration,expected",
    [
        (0, None, 820_000, (0, 0.911)),
        (None, 0.98, 820_000, (0.091, 0.98)),
        (0, None, 10_000_000, (0, None)),
        (None, 0.98, 10_000_000, (None, 0.98)),
        (0, 0.98, 10_000_000, (0, 0.98)),
    ],
)
def test_manual_led_times_survive_detection(clip, start, end, duration, expected):
    movie = Movie.open(clip)
    sync = Sync(start, end, led=[[9, 8], [23, 24]])
    result = analyze(movie, sync, led_us=duration)
    assert (result.sync.t_on, result.sync.t_off) == pytest.approx(expected)


@pytest.mark.parametrize("restore_before", [True, False])
def test_restore_cannot_approve_changed_ocr(monkeypatch, restore_before):
    old = Analysis(readings=[Reading(1, 1, 2.05), Reading(2, 2, 12.10)])
    old.change("F001", "approve")
    old.change("F001", "exclude")
    if restore_before:
        old.change("F001", "restore")
    old.change("F002", "approve")
    new = Analysis(readings=[Reading(1, 1, 12.05), Reading(2, 2, 12.10)])
    monkeypatch.setattr("grip_analysis.video.analyze", lambda *a, **kw: new)
    result = reanalyze(None, old.sync, old, None, None)
    run = Run(None, status="video_only")
    if not restore_before:
        assert "사용자 제외" in match(run, [], result)[0].reason
        result.change("F001", "restore")
    changed, unchanged = match(run, [], result)
    assert not changed.approved and changed.approved_kg is None
    assert unchanged.approved and unchanged.peak
    result.change("F001", "approve")
    assert match(run, [], result)[0].approved_kg == 12.05


def test_missing_frame_keeps_correction_pending_after_reload(monkeypatch, store):
    run = Run(None, status="video_only")
    store.create(run)
    old = Analysis(readings=[Reading(3, 1, 2.05)])
    old.change("F003", "correct", 12.05)
    monkeypatch.setattr("grip_analysis.video.analyze", lambda *a, **kw: Analysis())
    result = reanalyze(None, old.sync, old, None, None)
    store.save(run.run_id, result)
    loaded = store.load(run.run_id)
    pair = match(run, [], loaded)[0]
    assert loaded.edits[:1] == old.edits
    assert pair.corrected_kg == 12.05 and not pair.approved
    assert "재검토" in pair.reason
    loaded.change("F003", "approve")
    assert match(run, [], loaded)[0].approved_kg == 12.05


def test_led_sync_uses_measured_duration_and_sample_times():
    # Simulate a 1 ms LED timing deviation and a final sample 1.5 ms late.
    run = Run(None, led_us=10_001_000)
    samples = [Sample(i, i * 20_000 + 12, i) for i in range(499)]
    samples.append(Sample(499, 9_981_500, 499))
    data = Analysis(
        Sync(2, 12, 0),
        [
            Reading(1, 2.08, 0.05),  # During the 120 ms start beep.
            Reading(2, 11.93, 9.95),
            Reading(3, 11.98, 10.00),
            Reading(4, 12, 10.05),
            Reading(5, 12.4, 10.10),  # END arrives after the LED went dark.
        ],
    )
    for r in data.readings:
        data.change(r.reading_id, "approve")
    start, near_end, last, off, after = match(run, samples, data)
    assert start.t_adc_ms == pytest.approx(80.008) and start.adc == 4
    assert near_end.t_adc_ms == pytest.approx(9930.993)
    assert near_end.window == "495 496 497 498"
    assert last.t_adc_ms == pytest.approx(9980.998) and last.window == "497 498 499"
    assert off.t_led_ms == pytest.approx(10_001) and off.window == "498 499"
    assert "표본 부족" in off.reason
    assert after.adc is None and not after.peak and "범위 밖" in after.reason


@pytest.mark.parametrize("first_time,lag_ms", [(1, 0), (2.05, 100)])
def test_out_of_range_approval_does_not_hide_valid_peaks(first_time, lag_ms):
    lag = lag_ms / 1000
    readings = [Reading(1, first_time, 12), Reading(2, 6 + lag, 3), Reading(3, 10 + lag, 5)]
    data = Analysis(Sync(2, 12, lag_ms), readings)
    for reading in readings:
        data.change(reading.reading_id, "approve")
    samples = [Sample(i, i * 20_000 + 12, i) for i in range(500)]
    run = Run(None, led_us=10_000_000)
    outside, *valid = match(run, samples, data)
    assert outside.approved and not outside.peak and "범위 밖" in outside.reason
    peaks = [(p.adc, p.approved_kg) for p in valid if p.peak and not p.reason]
    assert peaks == [(200, 3), (400, 5)]
    standalone = match(Run(None, status="video_only"), [], data)
    assert [p.approved_kg for p in standalone if p.peak] == [12]
