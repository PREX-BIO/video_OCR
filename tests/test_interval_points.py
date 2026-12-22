"""Time-grid points are derived views of continuous, approved LCD evidence."""

from copy import deepcopy

import pytest

from grip_analysis.alignment import match
from grip_analysis.domain import Analysis, Reading, Run, Sample, Sync
from grip_analysis.intervals import interval_points


def recording(condition, lag_ms=None):
    run = Run(condition, status="complete", complete=True, count=500, led_us=10_000_000)
    samples = [Sample(i, i * 20_000, 111 if i == 7 else 100 + i) for i in range(500)]
    # The video clock differs from the board clock. F102..113 display 2.35 kg
    # during [31, 271) ms of board time after correcting for display lag.
    sync = Sync(2, 13, lag_ms=lag_ms, period=0.1234, phase=0.04)
    frames = [
        {
            "frame": 100 + i,
            "seconds": 2 + 1.1 * (20 * i - 9 + (lag_ms or 0)) / 1000,
            "kg": 2.35 if 2 <= i < 14 else 2.75,
        }
        for i in range(22)
    ]
    data = Analysis(sync, [Reading(102, frames[2]["seconds"], 2.35)], frames=frames)
    data.change("F102", "auto_approve")
    return run, samples, data


@pytest.mark.parametrize("lag_ms", [None, 0, 120])
def test_board_bins_clip_adc_to_hold_and_leave_review_unchanged(condition, lag_ms):
    run, samples, data = recording(condition, lag_ms)
    data.set_photo("F102", 104)
    pairs = match(run, samples, data)
    before = deepcopy((run, samples, data, pairs))
    points = interval_points(run, samples, data, pairs)
    assert [p.x for p in points] == pytest.approx([0.05, 0.15, 0.25])
    assert [(p.low, p.adc, p.high) for p in points] == [
        (102, 103, 104),
        (105, 108, 111),
        (110, 111.5, 113),
    ]
    assert {(p.kg, p.reading_id, p.hold_low, p.hold_high) for p in points} == {
        (2.35, "F102", 102, 113)
    }
    assert (run, samples, data, pairs) == before


@pytest.mark.parametrize("action", [None, "exclude", "unapprove"])
def test_same_kg_does_not_extend_past_an_unapproved_reading(condition, action):
    run, samples, data = recording(condition)
    data.readings.append(Reading(106, data.frames[6]["seconds"], 2.35))
    if action:
        data.change("F106", "approve")
        data.change("F106", action)
    points = interval_points(run, samples, data, match(run, samples, data))
    assert [p.x for p in points] == pytest.approx([0.05])
    assert points[0].hold_high == 105


@pytest.mark.parametrize(
    "gap", ["missing frame", "missing time", "missing kg", "different kg", "ghost"]
)
def test_broken_frame_evidence_does_not_resume_on_its_own(condition, gap):
    run, samples, data = recording(condition)
    if gap == "missing frame":
        del data.frames[6]
    elif gap == "missing time":
        del data.frames[6]["seconds"]
    elif gap == "ghost":
        data.frames[6]["flags"] = ["인접 획 중첩으로 8 잔상 의심"]
    else:
        data.frames[6]["kg"] = None if gap == "missing kg" else 2.85
    points = interval_points(run, samples, data, match(run, samples, data))
    assert [p.x for p in points] == pytest.approx([0.05])
    assert points[0].hold_high <= 105


def test_next_approval_starts_its_own_range(condition):
    run, samples, data = recording(condition)
    data.readings.append(Reading(114, data.frames[14]["seconds"], 2.75))
    data.change("F114", "approve")
    points = interval_points(run, samples, data, match(run, samples, data), step_ms=200)
    assert [p.x for p in points] == pytest.approx([0.1, 0.3])
    assert [(p.reading_id, p.kg, p.low, p.high) for p in points] == [
        ("F102", 2.35, 102, 111),
        ("F114", 2.75, 114, 119),
    ]


@pytest.mark.parametrize("missing", ["approval", "alignment", "samples", "frames", "matching time"])
def test_no_points_without_matching_evidence(condition, missing):
    run, samples, data = recording(condition)
    if missing == "approval":
        data.change("F102", "unapprove")
    elif missing == "alignment":
        data.sync.t_off = None
    elif missing == "samples":
        samples.clear()
    elif missing == "matching time":
        data.frames[2]["seconds"] += 0.01
    else:
        data.frames.clear()
    assert interval_points(run, samples, data, match(run, samples, data)) == []
