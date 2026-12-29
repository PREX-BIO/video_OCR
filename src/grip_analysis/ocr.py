"""Seven-segment contrast, refresh timing and temporal checks."""

import itertools
import json
import re
from dataclasses import dataclass, field, replace

import numpy as np

from .domain import Reading
from .lcd import (
    BACKLIGHT_OFF,
    BACKLIGHT_ON,
    CENTERS,
    TRANSITION,
    UNKNOWN,
    extract,
    states,
)
from .stroke_calibration import calibrate_strokes
from .temporal import FADE_WARNING, fading_digits, stroke_levels

__all__ = [
    "CENTERS",
    "DEFAULT_PERIOD",
    "PATTERNS",
    "Observation",
    "candidates",
    "decode_lcd",
    "decode_sequence",
    "refresh",
    "valid_display",
]

# top, upper right, lower right, bottom, lower left, upper left, middle
PATTERNS = (
    "1111110",
    "0110000",
    "1101101",
    "1111001",
    "0110011",
    "1011011",
    "1011111",
    "1110000",
    "1111111",
    "1111011",
)
DEFAULT_PERIOD = 0.1234


@dataclass
class Observation:
    kg: float | None
    confidence: float
    contrasts: list
    dots: list
    text: str = ""
    warning: str = ""
    digit_confidences: list = field(default_factory=list)
    color_weights: list = field(default_factory=list)
    flags: list = field(default_factory=list)
    backlight: str = ""
    tentative: str = ""


def valid_display(text):
    return re.fullmatch(r"(?:[0-9]|[1-9][0-9])\.[0-9]{2}", text) is not None


_PATTERNS = np.array([list(row) for row in PATTERNS] + [[0] * 7], dtype=np.float32)


def scales(sample):
    # The upper tail is more stable than the brightest stroke in a specular highlight.
    return np.sort(sample.contrast[:, :7].reshape(-1, 2), axis=0)[-6:-2].mean(axis=0)


def _decode(scores, reliability, sample, span, brightness_only):
    rows, dots = scores[:, :7], scores[:, 7]
    distance = np.sqrt(
        np.average(
            (rows[:, None, :] - _PATTERNS) ** 2,
            axis=2,
            weights=np.broadcast_to(reliability[:, None, :], (len(rows), 11, 7)),
        )
    )
    distance[-3:, 10] = np.inf  # Only the tens cell may be blank.
    order = distance.argsort(axis=1)
    best, second = np.take_along_axis(distance, order[:, :2], axis=1).T
    margin = second - best
    confidence = np.clip(1 - best, 0, 1) * np.clip(margin / 0.22, 0, 1)
    warning = ""
    if span[0] < 7 and (brightness_only or span[1] < 12):
        warning = "획 대비 부족"
    if len(rows) == 4:
        tens_level, next_level = np.median(sample.background[:2, :, 0], axis=1)
        if sample.saturation[0] > 0.03 or abs(tens_level - next_level) > max(48, 0.50 * span[0]):
            warning = "십의 자리 반사·가림"
        elif order[0, 0] == 10:
            faint = rows[0, 1:3].min() > 0.15 and (
                (not brightness_only and sample.contrast[0, 1:3, 1].min() > 0.21 * span[1])
                or span[0] > 60
                or sample.contrast[0, 1:3, 0].min() > 0.26 * span[0]
            )
            if rows[0].max() > 0.46 or faint:
                warning = "희미한 십의 자리"
            elif np.ptp(sample.background[0, :, 0]) > max(48, 0.6 * span[0]):
                warning = "십의 자리 가림"
    active = np.flatnonzero(dots[:-1] >= 0.38)
    if len(active) != 1 or active[0] != len(rows) - 3:
        warning = warning or "소수점 위치 불명확"
    text = "".join(str(i) for i in order[:, 0] if i < 10)
    text = text[:-2] + "." + text[-2:]
    if not valid_display(text):
        warning = warning or "자리 형식 불일치"
    tentative = ""
    if not warning and (np.any(best > 0.315) or np.any(margin < 0.045)):
        if best.max() <= 0.30:
            tentative = text
        warning = "숫자 획 불명확"
    return Observation(
        float(text) if not warning else None,
        float(confidence.min()) if not warning else 0.0,
        rows.round(3).tolist(),
        dots.round(3).tolist(),
        text if not warning else "",
        warning,
        digit_confidences=confidence.round(3).tolist(),
        tentative=tentative,
    )


def score(sample, mode, calibration=None, *, brightness_only=False, strokes=None):
    """Normalize each channel separately and attenuate unreliable flanks."""
    span = scales(sample)
    ref = span if calibration is None else 0.7 * span + 0.3 * calibration
    lower = np.maximum([8, 13], ref * [0.66, 0.68])
    local = np.sort(sample.contrast[:, :7], axis=1)[:, -2]
    if mode == "on":
        denom = np.maximum(lower, np.minimum(local * 1.08, ref * 1.2))
    else:
        denom = np.maximum(lower, np.minimum(local * 0.87, ref * 0.92))
    normalized = sample.contrast / denom[:, None]
    normalized[:, 7] = sample.contrast[:, 7] / np.maximum([8, 13], ref * 0.9)
    light, color = np.moveaxis(np.clip(normalized, 0, 1), -1, 0)
    spread = np.ptp(sample.background[:, :, 0], axis=1)
    glare = np.clip((spread - 26) / 44, 0, 1)
    # Blue excess can recover a pale digit, but a neutral LCD has little chroma signal.
    usable = np.clip((ref[1] - 6) / max(13, ref[0] * 0.55), 0, 1)
    base = 0.26 if mode == "on" else 0.42
    weights = (base + (0.80 - base) * glare) * usable
    blend = np.tile(weights[:, None], (1, 8))
    # A reflection changes rapidly across the stroke; the sign of the flanks matters.
    unreliable = np.clip(sample.uneven[:, :, 0] / (2 * denom[:, :1]), 0, 1)
    blend[:, 7] *= 0.5
    # Outer bars lack a second flank. Compare their background with darker
    # regions of the same cell to detect the bright side of a reflection.
    shift = sample.background[:, :, 0] - sample.background[:, :, 0].min(axis=1, keepdims=True)
    reflected = np.maximum(unreliable, np.clip(shift / denom[:, :1], 0, 1))
    blend[:, :7] *= 0.48 + 0.52 * reflected[:, :7]
    # Even a bright false edge can have neutral colour on *both* sides of glare.
    # Where the local gradient is steep, rely more heavily on chromatic evidence.
    blend[:, :7] = np.maximum(blend[:, :7], 0.8 * usable * reflected[:, :7])
    if brightness_only:
        blend.fill(0)
    if strokes is not None:
        mask = strokes.mask
        if brightness_only:
            light[:, :7][mask] = strokes.brightness_check[mask]
        else:
            light[:, :7][mask] = strokes.channels[..., 0][mask]
            color[:, :7][mask] = strokes.channels[..., 1][mask]
            # Blue excess separates faint remnants from newly active bars.
            blend[:, :7][mask] = np.maximum(blend[:, :7][mask], strokes.color_weight)
    scores = light + blend * (color - light)
    reliability = 1 - 0.45 * unreliable[:, :7]
    obs = _decode(scores, reliability, sample, span, brightness_only)
    obs.color_weights = blend[:, :7].mean(axis=1).round(3).tolist()
    if np.any(glare > 0.45) or np.any(sample.saturation > 0.03):
        obs.flags.append("반사광·가림 주의")
    return obs


def decode_lcd(image, digits=4, mode="auto"):
    """Rectified RGB image with equal-pitch cells including the right-hand dots."""
    h, w = image.shape[:2]
    if digits not in (3, 4) or not h or w / h < digits * 0.50:
        return Observation(None, 0, [], [], warning="표시 영역 잘림")
    sample = extract(image, digits)
    return _combine([score(sample, name) for name in _modes(states([sample])[0], mode)])


def _modes(state, forced):
    if forced != "auto":
        return [forced]
    if state == BACKLIGHT_ON:
        return ["on"]
    if state == BACKLIGHT_OFF:
        return ["off"]
    return ["on", "off"]


def _combine(options):
    primary = max(options, key=lambda o: o.confidence)
    if len(options) == 1:
        return primary
    if options[0].text == options[1].text and primary.confidence >= 0.15:
        return primary
    return replace(
        primary, kg=None, text="", confidence=0.0, warning="백라이트 전환 · 인접 프레임 확인 필요"
    )


def _support(observations, times, i, period):
    """Compare independent neighbours only. Never propagate inferred results."""
    near = [
        observations[j]
        for j in range(max(0, i - 2), min(len(times), i + 3))
        if j != i
        and abs(times[j] - times[i]) < period * 0.48
        and observations[j].text
        and observations[j].confidence >= 0.14
    ]
    if len(near) >= 2 and len({o.text for o in near}) == 1:
        return near[0].text
    return ""


def decode_sequence(samples, frames, times, forced="auto", cancelled=lambda: False):
    """Calibrate channels per lighting condition, retaining the raw and selected evidence."""
    lighting = states(samples)
    calibration = {}
    strokes = {}
    for state, name in [(BACKLIGHT_ON, "on"), (BACKLIGHT_OFF, "off")]:
        values = [
            scales(s)
            for s, label in zip(samples, lighting, strict=True)
            if s is not None and label == state
        ]
        if values:
            calibration[name] = np.median(values, axis=0)
            if forced in ("auto", name):
                strokes.update(
                    calibrate_strokes(samples, frames, times, lighting, state, calibration[name])
                )
    observations, alternatives = [], {}
    for i, (s, state, frame) in enumerate(zip(samples, lighting, frames, strict=True)):
        if cancelled():
            raise InterruptedError("영상 분석 중단")
        modes = _modes(state, forced)
        mode = modes[0] if len(modes) == 1 else "dual"
        frame.update(backlight=state, used_mode=mode, brightness_text="")
        if s is None:
            obs = Observation(None, 0, [], [], warning=frame["warning"])
        else:
            bars = strokes.get(i)
            if bars is not None:
                frame["stroke_calibrated"] = True
            options = [score(s, m, calibration.get(m), strokes=bars) for m in modes]
            obs = _combine(options)
            if len(options) > 1:
                alternatives[i] = options
                frame["alternatives"] = {
                    m: [o.text, o.confidence] for m, o in zip(modes, options, strict=True)
                }
            frame["brightness_text"] = _combine(
                [score(s, m, calibration.get(m), brightness_only=True, strokes=bars) for m in modes]
            ).text
        obs.backlight = state
        frame.update(raw_text=obs.text, raw_warning=obs.warning, tentative=obs.tentative)
        observations.append(obs)
    original = observations.copy()
    for i, (obs, frame) in enumerate(zip(original, frames, strict=True)):
        if i in alternatives and not obs.text:
            support = _support(original, times, i, DEFAULT_PERIOD)
            match = [o for o in alternatives[i] if support and o.text == support]
            if match:
                obs = max(match, key=lambda o: o.confidence)
                obs.flags.append("인접 프레임 일치")
                observations[i] = obs
        elif obs.tentative:
            # A weak runner-up margin may be resolved by a nearby stable pair.
            # Never fill missing strokes, missing dots or an occluded tens cell.
            for direction in (-1, 1):
                j, k = i + direction, i + 2 * direction
                if not 0 <= k < len(times) or abs(times[k] - times[i]) > DEFAULT_PERIOD * 0.45:
                    continue
                if (
                    original[j].text == original[k].text == obs.tentative
                    and max(original[j].confidence, original[k].confidence) >= 0.35
                ):
                    obs = replace(
                        obs,
                        kg=float(obs.tentative),
                        text=obs.tentative,
                        warning="",
                        confidence=min(0.35, original[j].confidence, original[k].confidence),
                        flags=[*obs.flags, "인접 두 프레임으로 확인"],
                    )
                    observations[i] = obs
                    break
        obs.backlight = frame["backlight"]
        if 0 < frame["tracking_confidence"] < 0.5:
            obs.flags.append("LCD 추적 신뢰도 낮음")
        if obs.kg is not None:
            previous = next((o for o in reversed(original[max(0, i - 3) : i]) if o.text), None)
            if previous and previous.kg > obs.kg:
                obs.flags.append("최대값 유지 중 감소")
            if i and i + 1 < len(original) and original[i - 1].kg != obs.kg != original[i + 1].kg:
                obs.flags.append("숫자 전환·잔상 의심")
        frame.update(
            kg=obs.kg,
            text=obs.text,
            warning=obs.warning,
            confidence=obs.confidence,
            segments=obs.contrasts,
            dots=obs.dots,
            flags=obs.flags,
            digit_confidences=obs.digit_confidences,
            color_weights=obs.color_weights,
        )
    _flag_overlaps(observations, times)
    return observations


def _flag_overlaps(observations, times):
    # A transient 8 can be the union of two perfectly valid neighbouring glyphs.
    # Mark the evidence, leaving both the value and original PTS intact.
    for i, obs in enumerate(observations):
        if "8" not in obs.text:
            continue
        sides = []
        for step in (-1, 1):
            j = i + step
            while 0 <= j < len(times) and abs(times[j] - times[i]) < DEFAULT_PERIOD:
                other = observations[j]
                if other.text and other.text != obs.text:
                    sides.append(other.text.rjust(5))
                    break
                j += step
        if len(sides) == 2:
            for a, cur, b in zip(sides[0], obs.text.rjust(5), sides[1], strict=True):
                if (
                    cur == "8"
                    and a.isdigit()
                    and b.isdigit()
                    and "8" not in (a, b)
                    and np.maximum(_PATTERNS[int(a)], _PATTERNS[int(b)]).all()
                ):
                    obs.flags.append("인접 획 중첩으로 8 잔상 의심")
                    break


def _stroke_grid(times, obs):
    """Find periodic stroke onsets. Fading bars can last longer than a refresh."""
    event_times, weights = [], []
    for i, (prev, cur) in enumerate(itertools.pairwise(obs), 1):
        if not prev.contrasts or not cur.contrasts or prev.backlight != cur.backlight:
            continue
        if cur.backlight in (TRANSITION, UNKNOWN) or times[i] - times[i - 1] > 0.06:
            continue
        rise = np.asarray(cur.contrasts) - np.asarray(prev.contrasts)
        strength = np.maximum(rise - 0.20, 0).sum()
        if strength > 0:
            event_times.append(times[i])
            weights.append(strength)
    if len(weights) < 8 or np.ptp(event_times) < 1:
        return None
    periods = np.arange(0.09, 0.16001, 0.00005)
    votes = np.zeros(len(periods), dtype=complex)
    for t, strength in zip(event_times, weights, strict=True):
        votes += strength * np.exp(2j * np.pi * t / periods)
    k = np.argmax(np.abs(votes))
    if abs(votes[k]) < 0.55 * sum(weights):
        return None
    period = float(periods[k])
    # Sample late in the cycle after the previous digit has faded.
    return float((np.angle(votes[k]) / (2 * np.pi) + 0.60) * period), period


def refresh(times, obs):
    """Fit a time grid to centers of clear plateaus. Missing refreshes are integer gaps."""
    return _stroke_grid(times, obs) or _plateau_grid(times, obs)


def _plateau_grid(times, obs):
    centers = []
    i = 0
    while i < len(obs):
        j = i + 1
        while j < len(obs) and obs[j].kg == obs[i].kg:
            j += 1
        if obs[i].kg is not None and 2 <= j - i and times[j - 1] - times[i] <= 0.18:
            centers.append((times[i] + times[j - 1]) / 2)
        i = j
    if not centers:
        return times[0], DEFAULT_PERIOD
    if len(centers) < 3:
        return centers[0], DEFAULT_PERIOD
    x = np.array(centers)
    # Robust timing fit. A missed refresh may leave a gap of several cycles.
    best = (-1, DEFAULT_PERIOD, x[0])
    for period in np.arange(0.09, 0.1601, 0.0001):
        offsets = x[0] + np.arange(-0.3, 0.31, 0.05) * period
        ticks = (x[:, None] - offsets) / period
        residual = np.abs(ticks - np.rint(ticks))
        scores = np.maximum(0, 1 - (residual / 0.25) ** 2).sum(axis=0)
        k = scores.argmax()
        score = scores[k] - abs(period - DEFAULT_PERIOD) * 5
        if score > best[0]:
            best = score, period, offsets[k]
    _, period, phase = best
    for _ in range(3):
        ticks = np.rint((x - phase) / period)
        keep = np.abs(x - phase - ticks * period) < 0.21 * period
        if len(set(ticks[keep])) < 3:
            break
        period, phase = np.polyfit(ticks[keep], x[keep], 1)
    return float(phase), float(period)


def _changed_unknown(obs, earlier, later):
    """Repeated glare can conceal a real refresh. Keep a review point if at
    least two strong stroke changes persist across the adjacent frames."""
    if later - earlier < 3 or later + 1 >= len(obs):
        return False
    windows = [obs[max(0, i - 1) : i + 2] for i in (earlier, later)]
    if any(not o.contrasts for window in windows for o in window):
        return False
    before, after = (np.median([o.contrasts for o in window], axis=0) for window in windows)
    return np.count_nonzero(np.abs(before - after) >= 0.5) >= 2


def candidates(times, obs, *, first_frame=0, check_gaps=False):
    if not len(times) or len(obs) != len(times) or np.any(np.diff(times) <= 0):
        raise ValueError("영상 시각이 없거나 순서가 잘못되었습니다.")
    fitted = _stroke_grid(times, obs)
    phase, period = fitted or _plateau_grid(times, obs)
    levels = stroke_levels(obs) if fitted else {}
    readings = []
    start = int(np.ceil((times[0] - phase) / period - 0.25))
    end = int(np.floor((times[-1] - phase) / period + 0.25))
    ts = np.asarray(times)
    last = None
    for n in range(start, end + 1):
        target = phase + n * period
        pos = int(np.searchsorted(ts, target))
        near = range(max(0, pos - 1), min(len(ts), pos + 1))
        k = min(near, key=lambda i: abs(ts[i] - target))
        choices = [
            i
            for i in range(max(0, k - 2), min(len(ts), k + 3))
            if abs(ts[i] - target) <= period * 0.46 and obs[i].kg is not None
        ]

        def stable(i):
            return (
                i + 1 < len(obs)
                and obs[i + 1].kg == obs[i].kg
                and ts[i + 1] - ts[i] < period * 0.7
                and min(obs[i].confidence, obs[i + 1].confidence) > 0.02
            )

        valid = [i for i in choices if stable(i) and abs(ts[i] - target) < period * 0.20]
        pick = min(valid or choices, key=lambda i: abs(ts[i] - target), default=None)
        # A fading bar can form a valid, repeated glyph before settling. Keep
        # strong direct reads and never feed extrapolations back into frame votes.
        strong = any(max(obs[i].confidence, obs[i + 1].confidence) >= 0.50 for i in valid)
        fit = fading_digits(ts, obs, target, period, levels, _PATTERNS) if levels else None
        if fit and valid_display(fit[0]) and (pick is None or obs[pick].text != fit[0]):
            text, projected, lo, hi = fit
            # A real glyph can settle just after the two-frame neighbourhood.
            # Require repeated support before preferring it to another clear read.
            direct = [
                i
                for i in range(lo, min(hi + 2, len(obs)))
                if obs[i].text == text
                and abs(ts[i] - target) <= period * 0.46
                and (not strong or (i > pick and stable(i)))
            ]
            if direct:
                valid = [i for i in valid if i in direct]
                pick = min(valid or direct, key=lambda i: abs(ts[i] - target))
            elif not strong:
                if not readings or readings[-1].text != text:
                    evidence = json.dumps(
                        {
                            "target": round(target, 6),
                            "nearest": first_frame + k,
                            "checked": first_frame + k,
                            "flags": obs[k].flags,
                            "backlight": obs[k].backlight,
                            "segments": obs[k].contrasts,
                            "dots": obs[k].dots,
                            "original": obs[k].text,
                            "settled_segments": projected,
                            "window": [first_frame + lo, first_frame + hi],
                        },
                        ensure_ascii=False,
                    )
                    readings.append(
                        Reading(k, float(ts[k]), float(text), evidence, FADE_WARNING, text=text)
                    )
                continue
        if pick is None:
            if obs[k].warning and (
                not readings
                or (
                    readings[-1].frame < k
                    and (
                        readings[-1].warning != obs[k].warning
                        or (
                            check_gaps
                            and readings[-1].kg is None
                            and _changed_unknown(obs, readings[-1].frame, k)
                        )
                    )
                )
            ):
                readings.append(
                    Reading(
                        k,
                        float(ts[k]),
                        None,
                        json.dumps({"segments": obs[k].contrasts, "dots": obs[k].dots}),
                        obs[k].warning,
                    )
                )
            continue
        kg = obs[pick].kg
        warning = "" if valid else "잔상·다음 프레임 확인 필요"
        # If the display is transiently larger than the following clear plateau, hold it.
        following = [
            obs[i].kg
            for i in range(pick + 1, min(len(ts), pick + 8))
            if ts[i] - ts[pick] <= period * 0.8 and obs[i].kg is not None and stable(i)
        ]
        if following and kg > following[-1] and following[-1] not in (0, None):
            warning = "잔상 의심"
        if any("잔상" in f or "추적" in f for f in obs[pick].flags):
            warning = warning or "잔상·추적 확인 필요"
        if last is not None and kg < last:
            warning = warning or "최대값 유지 중 감소"
        first = pick
        if valid:
            while first > 0 and obs[first - 1].kg == kg and stable(first - 1):
                first -= 1
        if (readings and first <= readings[-1].frame) or last == kg:
            continue
        # Replace a pending estimate with its directly observed plateau.
        if (
            readings
            and readings[-1].warning == FADE_WARNING
            and readings[-1].kg == kg
            and ts[first] - readings[-1].t_read < 1.5 * period
        ):
            readings.pop()
        if not warning:
            last = kg
        evidence = json.dumps(
            {
                "target": round(target, 6),
                "nearest": first_frame + k,
                "checked": first_frame + pick,
                "flags": obs[pick].flags,
                "backlight": obs[pick].backlight,
                "segments": obs[first].contrasts,
                "dots": obs[first].dots,
                "confidence": round(obs[first].confidence, 3),
            },
            ensure_ascii=False,
        )
        readings.append(
            Reading(first, float(ts[first]), kg, evidence, warning, text=obs[first].text)
        )
    if first_frame:
        readings = [replace(r, frame=first_frame + r.frame) for r in readings]
    return readings, phase, period
