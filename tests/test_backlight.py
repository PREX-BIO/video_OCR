"""Display-only tests. The two light sources have intentionally unrelated timing."""

import json
from dataclasses import replace

import numpy as np
import pytest

from grip_analysis.demo import display
from grip_analysis.domain import Sync
from grip_analysis.lcd import (
    BACKLIGHT_OFF,
    BACKLIGHT_ON,
    TRANSITION,
    UNKNOWN,
    channels,
    extract,
    states,
)
from grip_analysis.ocr import decode_lcd, decode_sequence, score
from grip_analysis.video import analyze, diagnostics, guide, reanalyze


def unlit(kg):
    matrix = display(kg, 4)
    return np.where(matrix[:, :, :1] > 180, [80, 82, 73], [35, 43, 54]).astype(np.uint8)


def test_signed_rgb_blue_excess():
    result = channels(np.array([[0, 0, 255], [255, 255, 0]], dtype=np.uint8))
    assert result.dtype == np.float32
    assert result[:, 1].tolist() == [510, -510]


@pytest.mark.parametrize("position", range(4))
def test_glare_on_any_digit(position):
    rgb = unlit(55.55)
    x = 90 * position
    # A neutral reflection alongside the inactive lower left bar looks like a 6.
    rgb[95:142, x + 31 : x + 46] += 105
    features = extract(rgb, 4)
    assert score(features, "off", brightness_only=True).text.replace(".", "")[position] == "6"
    o = decode_lcd(rgb)
    assert o.text == "55.55" and "반사광" in o.flags[0]
    assert np.argmax(o.color_weights) == position
    assert (np.array(o.contrasts) <= 1).all()


@pytest.mark.parametrize("kg", [0, 2.73, 9.95, 10, 10.05, 17.28, 45.89])
def test_off_and_greyscale(kg):
    rgb = unlit(kg)
    assert decode_lcd(rgb).kg == kg
    assert decode_lcd(rgb.mean(axis=-1)).kg == kg
    rgb[:, :90] = 0
    assert decode_lcd(rgb).kg is None


def test_transition_both_models_and_missing_exposure():
    sample = extract(unlit(4.32), 4)
    on = replace(sample, lighting=(91, 194))
    mid = replace(sample, lighting=(49, 127))
    samples = [on, on, sample, on, on, mid, sample, sample, None]
    expected = [BACKLIGHT_ON] * 5 + [TRANSITION, BACKLIGHT_OFF, BACKLIGHT_OFF, UNKNOWN]
    assert states(samples).tolist() == expected
    frames = [{"tracking_confidence": 1.0, "warning": "LCD 추적 불가"} for _ in samples]
    obs = decode_sequence(samples, frames, np.arange(len(samples)) / 60)
    assert frames[5]["used_mode"] == "dual"
    assert set(frames[5]["alternatives"]) == {"on", "off"}
    assert obs[5].text == "4.32" and not obs[-1].text
    assert frames[-1]["warning"] == "LCD 추적 불가"
    json.dumps(frames, allow_nan=False)


def test_decreasing_and_overlaid_digits_preserved():
    values = [6.05] * 3 + [6.85] * 2 + [6.25] * 3
    frames = [{"tracking_confidence": 1} for _ in values]
    obs = decode_sequence(
        [extract(unlit(x), 4) for x in values], frames, np.arange(len(values)) / 60
    )
    assert [o.kg for o in obs] == values
    assert frames[3]["text"] == frames[3]["raw_text"] == "6.85"
    assert any("중첩" in f for f in frames[3]["flags"])
    assert any("감소" in f for f in frames[5]["flags"])


@pytest.mark.parametrize("break_before", ["none", "gap", "light", "tracking"])
def test_unlit_residual_bars_use_colour_and_separate_pts_luminance_check(break_before):
    nine = extract(unlit(0.90), 4)
    four = extract(unlit(0.40), 4)
    # The top and bottom strokes have lost their colour but are still dark.
    residual = replace(four, contrast=four.contrast.copy())
    residual.contrast[2, [0, 3], 0] = 0.6 * nine.contrast[2, [0, 3], 0]
    assert score(residual, "off").text == "0.90"
    samples = [nine] * 30 + [residual] + [four] * 30
    times = np.arange(len(samples)) / 60
    frames = [{"tracking_confidence": 1} for _ in samples]
    if break_before == "gap":
        times[30:] += 0.2
    elif break_before == "light":
        samples[28:30] = [replace(nine, lighting=(112, 195))] * 2
    elif break_before == "tracking":
        frames[29]["tracking_confidence"] = 0.1
    original = residual.contrast.copy()
    obs = decode_sequence(samples, frames, times)
    assert obs[30].text == "0.40" and frames[30]["stroke_calibrated"]
    assert frames[30]["brightness_text"] == ("0.40" if break_before == "none" else "0.90")
    np.testing.assert_array_equal(residual.contrast, original)


@pytest.mark.parametrize("case", ["static", "glare", "monochrome", "forced_on", "short"])
def test_no_variable_stroke_calibration_without_usable_off_levels(case):
    samples = [extract(unlit(value), 4) for value in (3.80, 3.15)]
    if case == "glare":
        for sample in samples:
            sample.background[2, 0, 0] += 80
    if case == "monochrome":
        for sample in samples:
            sample.contrast[..., 1] = 0
    sequence = [samples[0]] * 50 if case == "static" else samples * (6 if case == "short" else 25)
    frames = [{"tracking_confidence": 1} for _ in sequence]
    decode_sequence(
        sequence, frames, np.arange(len(sequence)) / 60, "on" if case == "forced_on" else "auto"
    )
    assert not any(f.get("stroke_calibrated") for f in frames)


def test_stroke_calibration_preserves_ambiguous_tens_and_missing_dot():
    nine, ten = (extract(unlit(value), 4) for value in (9.95, 10.00))
    faint = replace(nine, contrast=nine.contrast.copy())
    faint.contrast[0, 1:3] = ten.contrast[0, 1:3] * 0.3
    no_dot = replace(ten, contrast=ten.contrast.copy())
    no_dot.contrast[1, 7] = 0
    samples = [nine] * 25 + [faint, no_dot] + [ten] * 25
    frames = [{"tracking_confidence": 1} for _ in samples]
    obs = decode_sequence(samples, frames, np.arange(len(samples)) / 60)
    assert all(f["stroke_calibrated"] for f in frames)
    assert (obs[24].text, obs[27].text) == ("9.95", "10.00")
    assert obs[25].warning == "희미한 십의 자리" and not obs[25].text
    assert obs[26].warning == "소수점 위치 불명확" and not obs[26].text


@pytest.mark.parametrize("fps,expected", [(60, True), (120, False)])
def test_lit_persistence_is_measured_in_seconds(fps, expected):
    # Same sequence of pixel values, different physical fall time. A fast
    # display should keep the ordinary lit decoder, even with strong chroma.
    eight = replace(extract(unlit(1.18), 4), lighting=(95, 185))
    one = replace(extract(unlit(1.11), 4), lighting=(95, 185))
    transition = []
    for level in (0.95, 0.82, 0.70, 0.57, 0.44, 0.31, 0.18, 0.05):
        response = np.array([level, max(0, level - 0.3)])
        contrast = one.contrast + response * (eight.contrast - one.contrast)
        transition.append(replace(one, contrast=contrast))
    samples = ([eight] * 10 + transition + [one] * 10) * 3
    frames = [{"tracking_confidence": 1} for _ in samples]
    obs = decode_sequence(samples, frames, np.arange(len(samples)) / fps)
    assert all(f.get("stroke_calibrated", False) == expected for f in frames)
    assert obs[0].text == "1.18" and obs[-1].text == "1.11"
    if expected:
        assert obs[13].text == "1.11"


class TwoLights:
    path = "memory"
    pts = tuple(200 + i * 20 + i % 3 for i in range(60))
    times = tuple((p - 200) / 1000 for p in pts)

    @staticmethod
    def at(index, rotation=0):
        rgb = np.full((240, 440, 3), 30, np.uint8)
        rgb[6:25, 8:28] = 250 if 6 <= index < 54 else 0
        kg = 9.95 if index < 34 else 10.0
        rgb[40:200, 40:400] = display(kg, 4) if index < 25 else unlit(kg)
        return rgb

    def frames(self, rotation=0):
        for i in range(len(self.times)):
            yield i, self.at(i, rotation)


def test_lcd_switch_does_not_end_capture_or_move_led_times():
    m = TwoLights()
    cfg = Sync(
        lcd=[[40, 40], [400, 40], [400, 200], [40, 200]], roi_mode="fixed", led=[[9, 8], [22, 22]]
    )
    a = analyze(m, cfg)
    assert [r.text for r in a.readings] == ["9.95", "10.00"]
    assert tuple(f["pts"] for f in a.frames) == m.pts
    assert {tuple(map(tuple, f["lcd"])) for f in a.frames} == {tuple(map(tuple, cfg.lcd))}
    assert a.frames[24]["backlight"] == BACKLIGHT_ON and a.frames[25]["backlight"] == BACKLIGHT_OFF
    assert a.frames[24]["kg"] == a.frames[25]["kg"] == 9.95
    assert (a.sync.t_on, a.sync.t_off) == pytest.approx(
        ((m.times[5] + m.times[6]) / 2, (m.times[53] + m.times[54]) / 2)
    )
    a.sync.t_on = 0.125
    a.sync.t_off = None
    a.change(a.readings[0].reading_id, "correct", 9.94)
    for mode in ["on", "off"]:
        b = reanalyze(m, replace(a.sync, backlight_mode=mode), a, lambda *_: None, lambda: False)
        assert b.sync.t_on == 0.125 and b.sync.t_off is None
        assert [f["led"] for f in a.frames] == [f["led"] for f in b.frames]
        assert b.frames[25]["backlight"] == BACKLIGHT_OFF
        assert {f["used_mode"] for f in b.frames} == {mode}
        assert b.edits[:1] == a.edits
    record = a.frames[25]
    assert guide(m, a.sync, 25, record, include_record=True)[-1] == record
    detail = diagnostics(m, a.sync, 25, record)
    assert detail["rectified"].shape == (160, 360, 3)
    for key in ["original", "brightness", "color"]:
        assert detail[key].size and detail[key].dtype == np.uint8
    assert analyze(m, replace(cfg, led=[])).sync.t_off is None
