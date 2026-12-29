"""LCD bars may fade across the entire sampling window of one refresh."""

import json
from copy import deepcopy

import numpy as np
import pytest

from grip_analysis import ocr
from grip_analysis.auto_review import auto_review
from grip_analysis.domain import Analysis, Run, Sample, Sync
from grip_analysis.lcd import BACKLIGHT_OFF, BACKLIGHT_ON, TRANSITION
from grip_analysis.temporal import FADE_WARNING


@pytest.fixture
def sequence(monkeypatch):
    # The phase is at 60% of the period. Sample away from grid points so a
    # projected candidate must still retain the original PTS and frame number.
    period = 0.12
    phase = period * 0.6
    monkeypatch.setattr(ocr, "_stroke_grid", lambda *_: (phase, period))
    ts = (np.arange(40) + 0.5) * period / 8

    def build(final_digit=3, state=BACKLIGHT_ON):
        rows = []
        for i in range(len(ts)):
            text = "1.17" if i < 16 else "1.28" if i < 24 else "1.32"
            bars = [[0.0] * 7, *[list(map(float, ocr.PATTERNS[int(c)])) for c in text if c != "."]]
            if 16 <= i < 24:
                # A raw 8 from the union of the active glyph and fading bars.
                for j, on in enumerate(ocr.PATTERNS[final_digit]):
                    if on == "0":
                        bars[-1][j] = 1 - (i - 16) * 0.085
            rows.append(
                ocr.Observation(float(text), 0.22, bars, [0, 1, 0, 0], text=text, backlight=state)
            )
        return ts, rows

    return build


@pytest.mark.parametrize("digit", [0, 3, 5, 9])
@pytest.mark.parametrize("state", [BACKLIGHT_OFF, BACKLIGHT_ON])
def test_fading_candidate_is_review_only_with_original_evidence(sequence, condition, digit, state):
    ts, obs = sequence(digit, state)
    before = deepcopy(obs)
    rows, phase, period = ocr.candidates(ts, obs, first_frame=100)
    assert obs == before
    assert [r.text for r in rows] == ["1.17", f"1.2{digit}", "1.32"]
    proposal = rows[1]
    assert proposal.warning == FADE_WARNING
    assert (proposal.frame, proposal.t_read) == (120, ts[20])
    evidence = json.loads(proposal.evidence)
    assert evidence["original"] == "1.28"
    assert evidence["segments"] == obs[20].contrasts
    assert evidence["window"][0] < 120 < evidence["window"][1]
    assert evidence["settled_segments"][-1] != evidence["segments"][-1]

    run = Run(condition, status="complete", complete=True, count=500, led_us=10_000_000)
    samples = [Sample(i, i * 20_000, 100) for i in range(500)]
    data = Analysis(Sync(t_on=0, t_off=10, phase=phase, period=period), rows)
    data.frames = [
        {
            "frame": i + 100,
            "seconds": t,
            "text": o.text,
            "raw_text": o.text,
            "brightness_text": o.text,
            "confidence": 0.9,
            "tracking_confidence": 1.0,
        }
        for i, (t, o) in enumerate(zip(ts, obs, strict=True))
    ]
    assert auto_review(run, samples, data) == {proposal.reading_id: FADE_WARNING}


@pytest.mark.parametrize(
    "changed",
    [
        {"backlight": TRANSITION},
        {"backlight": BACKLIGHT_OFF},
        {"flags": ["LCD 추적 신뢰도 낮음"]},
        {"flags": ["반사광·가림 주의"]},
        {"warning": "희미한 십의 자리", "kg": None, "text": ""},
        {"warning": "소수점 위치 불명확", "kg": None, "text": ""},
        {"confidence": 0.75},
    ],
)
def test_unreliable_motion_or_strong_direct_read_disables_projection(sequence, changed):
    ts, obs = sequence()
    for field, value in changed.items():
        setattr(obs[20], field, value)
    rows = ocr.candidates(ts, obs)[0]
    assert [r.text for r in rows] == ["1.17", "1.28", "1.32"]
    assert not any(r.warning == FADE_WARNING for r in rows)


def test_true_eight_and_missing_frames_are_not_extrapolated(sequence):
    ts, obs = sequence(8)
    assert [r.text for r in ocr.candidates(ts, obs)[0]] == ["1.17", "1.28", "1.32"]
    ts, obs = sequence()
    del obs[19]
    ts = np.delete(ts, 19)
    assert [r.text for r in ocr.candidates(ts, obs)[0]] == ["1.17", "1.28", "1.32"]


def test_no_projection_from_weak_plateau_timing(sequence, monkeypatch):
    ts, obs = sequence()
    monkeypatch.setattr(ocr, "_stroke_grid", lambda *_: None)
    assert not any(r.warning == FADE_WARNING for r in ocr.candidates(ts, obs)[0])


def test_ambiguous_raw_glyph_may_only_be_proposed(sequence):
    ts, obs = sequence()
    for o in obs[16:24]:
        o.text = ""
        o.kg = None
        o.warning = "숫자 획 불명확"
    rows = ocr.candidates(ts, obs)[0]
    assert [r.text for r in rows] == ["1.17", "1.23", "1.32"]
    assert rows[1].warning == FADE_WARNING
    assert obs[20].kg is None


@pytest.mark.parametrize("first", [23, 24])
def test_direct_plateau_supersedes_pending_estimate_using_real_pts(sequence, first):
    ts, obs = sequence()
    for o in obs[first:]:
        o.kg = 1.23
        o.text = "1.23"
        o.contrasts[-1] = list(map(float, ocr.PATTERNS[3]))
    rows = ocr.candidates(ts, obs)[0]
    assert [r.text for r in rows] == ["1.17", "1.23"]
    assert (rows[1].frame, rows[1].t_read) == (first, ts[first])
    assert rows[1].warning != FADE_WARNING
