"""Automatic approvals must never convert weak or human decisions into labels."""

from copy import deepcopy
from dataclasses import replace

import pytest

from grip_analysis.alignment import match
from grip_analysis.auto_review import auto_review, review_queue
from grip_analysis.domain import Analysis, Reading, Run, Sample, Sync
from grip_analysis.temporal import FADE_WARNING


@pytest.fixture
def capture(condition):
    run = Run(condition, status="complete", complete=True, count=500, led_us=10_000_000)
    samples = [Sample(i, i * 20_000 + 6, 40) for i in range(500)]
    return run, samples


def series(*values):
    """Partial evidence, with original frame numbers and nonuniform PTS."""
    data = Analysis(Sync(t_on=3, t_off=13))
    for i, kg in enumerate(values):
        n = 200 + 6 * i
        t = 3.2 + 0.12 * i
        text = f"{kg:.2f}"
        data.readings.append(Reading(n, t, kg, text=text))
        for j, dt in enumerate((0, 0.021, 0.042, 0.061, 0.080, 0.1)):
            data.frames.append(
                {
                    "frame": n + j,
                    "seconds": t + dt,
                    "text": text,
                    "raw_text": text,
                    "brightness_text": text,
                    "kg": kg,
                    "tracking_confidence": 0.8,
                    "confidence": 0.79,
                }
            )
    return data


def test_auto_approve_only_led_samples_with_repeatable_evidence(capture):
    run, samples = capture
    data = series(0, 1.38, 2.36, 2.98)
    data.readings[3] = replace(data.readings[3], source="estimate")
    data.readings.extend([Reading(195, 2.99, 0), Reading(800, 13.05, 3.5)])
    data.frames[6]["flags"] = ["최대값 유지 중 감소"]
    data.frames[6].update(raw_text="", raw_warning="숫자 획 불명확")
    before = deepcopy(data)
    assert list(review_queue(run, samples, data)) == ["F200", "F206", "F212"]
    assert data == before
    assert auto_review(run, samples, data) == {}
    assert {e.action for e in data.edits} == {"auto_approve"}
    assert [p.approved_kg for p in match(run, samples, data) if p.approved] == [0, 1.38, 2.36]
    assert data.sync == before.sync and data.sync.lag_ms is None and not data.sync.confirmed
    assert data.frames == before.frames and data.readings == before.readings
    assert auto_review(run, samples, data) == {}
    assert len(data.edits) == 3 and not review_queue(run, samples, data)


def test_retain_missing_values_and_respect_prior_decisions(capture):
    data = series(1, 2, 3, 4, 5, 6, 7, 8, 9)
    data.readings[0] = Reading(200, 3.2, None, warning="가림")
    data.change("F206", "exclude")
    data.change("F212", "approve")
    data.change("F218", "correct", 4.03)
    data.change("F218", "invalidate")
    data.change("F224", "approve")
    data.change("F224", "invalidate")
    data.change("F230", "exclude")
    data.change("F230", "restore")
    data.change("F236", "auto_approve")
    data.change("F236", "invalidate")
    data.change("F242", "correct", 8.01)
    original = list(data.edits)
    queue = auto_review(*capture, data, protected=["F248"])
    assert list(queue) == ["F200", "F218", "F224", "F230", "F248"]
    assert queue["F200"] == "가림"
    assert data.edits[:-1] == original
    assert data.edits[-1].reading_id == "F236"
    assert set(queue) == set(review_queue(*capture, data))


@pytest.mark.parametrize(
    "change",
    [
        {"tracking_confidence": 0.2},
        {"confidence": 0.13},
        {"flags": ["인접 획 중첩으로 8 잔상 의심"]},
        {"raw_text": "", "raw_warning": "불명확"},
        {"brightness_text": "2.88"},
    ],
)
def test_uncertain_or_inferred_votes_stay_pending(capture, change):
    data = series(2.83)
    for frame in data.frames:
        frame.update(change)
    assert "F200" in auto_review(*capture, data)
    assert data.edits == []


def test_missing_evidence_time_gaps_and_end_padding_cannot_vote(capture):
    data = series(2)
    data.frames.clear()
    assert "F200" in auto_review(*capture, data)
    data = series(2)
    data.frames[1]["seconds"] += 1
    assert "F200" in auto_review(*capture, data)
    data = series(2)
    data.frames[1]["margin"] = True
    assert "F200" in auto_review(*capture, data)
    data.frames[0]["margin"] = True
    assert not auto_review(*capture, data) and not data.edits
    data = series(2)
    data.sync = Sync(t_on=0.75, t_off=10.75, lag_ms=2600)
    assert not auto_review(*capture, data) and not data.edits


def test_reflections_need_extra_support_and_no_disagreement(capture):
    data = series(2.72, 2.77, 2.83)
    for frame in data.frames:
        frame.update(flags=["반사광·가림 주의"], brightness_text="")
    data.frames[2]["text"] = ""
    data.frames[7]["brightness_text"] = "2.87"
    queue = auto_review(*capture, data)
    assert set(queue) == {"F200", "F206"}
    assert [e.reading_id for e in data.edits] == ["F212"]


def test_false_peak_does_not_poison_later_peaks(capture):
    data = series(6.42, 8.88, 6.71, 6.89, 7.12)
    assert list(auto_review(*capture, data)) == ["F206"]
    assert [p.approved_kg for p in match(*capture, data) if p.peak] == [6.42, 6.71, 6.89, 7.12]
    data = series(6.42, 6.22, 6.52)
    data.change("F200", "approve")
    assert "감소" in auto_review(*capture, data)["F206"]


def test_unreadable_gap_does_not_hide_an_outlier(capture):
    data = series(5.35, 8.92, 5.39, 5.42)
    data.readings[2] = replace(data.readings[2], kg=None, text="", warning="소수점 불명확")
    assert list(auto_review(*capture, data)) == ["F206", "F212"]
    assert [p.approved_kg for p in match(*capture, data) if p.peak] == [5.35, 5.42]


def test_one_clear_frame_needs_both_sides_and_rising_context(capture):
    data = series(2.2, 2.35, 2.55)
    data.readings[1] = replace(data.readings[1], warning="잔상·다음 프레임 확인 필요")
    data.frames[6]["flags"] = ["숫자 전환·잔상 의심"]
    for i in (5, 7):
        data.frames[i].update(
            raw_warning="숫자 획 불명확", text="", raw_text="", tentative="2.35", brightness_text=""
        )
    assert not auto_review(*capture, deepcopy(data))
    pending = deepcopy(data)
    pending.readings[2] = replace(pending.readings[2], warning=FADE_WARNING)
    assert list(auto_review(*capture, pending)) == ["F206", "F212"]
    pending.change("F212", "approve")
    assert not auto_review(*capture, pending)
    data.frames[5]["tentative"] = "2.38"
    assert list(auto_review(*capture, data)) == ["F206"]


def test_pending_projection_still_flags_a_preceding_spike(capture):
    data = series(2.2, 2.95, 2.55)
    data.readings[2] = replace(data.readings[2], warning=FADE_WARNING)
    assert list(auto_review(*capture, data)) == ["F206", "F212"]


def test_plateau_at_cut_can_confirm_an_off_grid_reading(capture):
    data = series(0, 0.12)
    data.readings[0] = replace(data.readings[0], warning="잔상·다음 프레임 확인 필요")
    assert not auto_review(*capture, deepcopy(data))
    data.frames[3]["margin"] = True
    assert list(auto_review(*capture, data)) == ["F200"]


def test_only_identified_overlap_can_explain_lower_raw_frames(capture):
    data = series(2.2, 2.35, 2.55)
    data.readings[1] = replace(data.readings[1], warning="잔상 의심")
    data.frames[10].update(kg=2.28, text="2.28")
    assert list(auto_review(*capture, deepcopy(data))) == ["F206"]
    data.frames[10]["flags"] = ["인접 획 중첩으로 8 잔상 의심"]
    assert not auto_review(*capture, data)


def test_no_automation_for_unlinked_or_readonly_measurements(capture):
    run, samples = capture
    data = series(1.23)
    for status in ("video_only", "incomplete"):
        assert auto_review(replace(run, status=status), samples, data) == {}
    data.sync.t_off = None
    assert not auto_review(run, samples, data)
    assert not review_queue(run, samples, data)
    assert not data.edits
