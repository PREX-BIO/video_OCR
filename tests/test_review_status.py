"""Review labels follow the actual decision, separately from peak eligibility."""

from copy import deepcopy

import pytest

from grip_analysis.alignment import match
from grip_analysis.auto_review import review_queue
from grip_analysis.domain import Analysis, Reading, Run, Sample, Sync
from grip_analysis.review_status import statuses


def labels(run, data, samples=()):
    before = deepcopy(data)
    pairs = match(run, samples, data)
    pending = review_queue(run, samples, data)
    result = statuses(run, data, pairs, pending)
    assert data == before
    return result


@pytest.mark.parametrize("synthetic", [False, True])
def test_approval_source_and_restore(condition, synthetic):
    run = Run(condition, status="complete", complete=True, synthetic=synthetic, led_us=10_000_000)
    samples = [Sample(i, i * 20_000, i) for i in range(500)]
    data = Analysis(
        Sync(2, 12),
        [
            Reading(100, 2, 0.0),
            Reading(110, 3, 1.0),
            Reading(120, 4, 1.0),
            Reading(130, 5, None, warning="가림"),
        ],
    )
    data.change("F100", "auto_approve")
    data.change("F110", "approve")
    data.change("F120", "correct", 0.0)
    expected = ["자동 승인", "승인", "수정 승인", "확인 필요"]
    assert labels(run, data, samples) == expected
    for row in data.readings:
        data.change(row.reading_id, "exclude")
    assert labels(run, data, samples) == ["제외"] * 4
    for row in data.readings:
        data.change(row.reading_id, "restore")
    assert labels(run, data, samples) == expected
    data.change("F100", "approve")
    assert labels(run, data, samples)[0] == "승인"


def test_invalidation_while_excluded_retains_correction_but_requires_confirmation():
    run = Run(None, status="video_only")
    data = Analysis(readings=[Reading(2, 0.25, 1.5), Reading(3, 0.5, 2.5)])
    data.change("F002", "auto_approve")
    data.change("F003", "correct", 2.45)
    for row in data.readings:
        data.change(row.reading_id, "exclude")
        data.change(row.reading_id, "invalidate")
    assert labels(run, data) == ["제외", "제외"]
    for row in data.readings:
        data.change(row.reading_id, "restore")
    assert labels(run, data) == ["확인 필요", "확인 필요"]
    data.change("F002", "approve")
    data.change("F003", "approve")
    assert labels(run, data) == ["승인", "수정 승인"]


def test_alignment_does_not_hide_manual_decisions(condition):
    run = Run(condition, status="complete", complete=True, led_us=10_000_000)
    data = Analysis(readings=[Reading(i, t, i / 10) for i, t in enumerate([0, 1, 2.01, 3, 12, 13])])
    data.change("F000", "exclude")
    data.change("F001", "approve")
    samples = [Sample(i, i * 20_000, i) for i in range(500)]
    assert labels(run, data, samples) == ["제외", "승인"] + ["정렬 대기"] * 4
    data.sync = Sync(2, 12, lag_ms=100)
    assert labels(run, data, samples) == [
        "제외",
        "승인",
        "범위 밖",
        "확인 필요",
        "범위 밖",
        "범위 밖",
    ]
    data.change("F000", "restore")
    assert labels(run, data, samples)[0] == "범위 밖"


def test_empty_window_needs_no_run():
    assert statuses(None, Analysis(), [], {}) == []


def test_unapprove_returns_automatic_and_corrected_labels_to_review(condition):
    run = Run(condition, status="complete", complete=True, led_us=10_000_000)
    samples = [Sample(i, i * 20_000, i) for i in range(500)]
    data = Analysis(Sync(1, 11), [Reading(8, 1.2, 0.3), Reading(9, 1.4, 0.6)])
    data.change("F008", "auto_approve")
    data.change("F009", "correct", 0.65)
    assert labels(run, data, samples) == ["자동 승인", "수정 승인"]
    data.change("F008", "unapprove")
    data.change("F009", "unapprove")
    assert labels(run, data, samples) == ["확인 필요", "확인 필요"]
    assert list(review_queue(run, samples, data)) == ["F008", "F009"]
    assert match(run, samples, data)[1].corrected_kg == 0.65
