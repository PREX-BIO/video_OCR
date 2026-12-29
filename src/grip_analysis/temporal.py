"""Recover a review candidate from fading LCD strokes in one measured refresh."""

import numpy as np

from .lcd import BACKLIGHT_OFF, BACKLIGHT_ON

FADE_WARNING = "잔상 보정 추정 · 확인 필요"


def _usable(o):
    return (
        len(o.contrasts) in (3, 4)
        and o.warning in ("", "숫자 획 불명확")
        and "LCD 추적 신뢰도 낮음" not in o.flags
        and "반사광·가림 주의" not in o.flags
    )


def stroke_levels(obs):
    """Estimate per-stroke levels without mixing light states or amplifying noise."""
    levels = {}
    for state in (BACKLIGHT_ON, BACKLIGHT_OFF):
        rows = [o.contrasts for o in obs if o.backlight == state and _usable(o)]
        if len(rows) >= 20 and all(len(r) == len(rows[0]) for r in rows):
            low, high = np.percentile(rows, [5, 95], axis=0)
            high = np.maximum(high, 0.6)
            low = np.minimum(low, np.minimum(0.35, high - 0.55))
            levels[state] = low, high - low
    return levels


def _trend(t, values):
    centered = t - t.mean()
    slope = np.einsum("i,ijk->jk", centered, values) / (centered @ centered)
    return values.mean(axis=0), slope


def fading_digits(ts, obs, target, period, levels, patterns):
    """Project only falling bars to a settled state. Never infer new lit bars.

    The stroke grid puts the target at 60% of a refresh. Fit a line to the
    middle of that refresh, with a second, later window for slow decay. All
    sample positions are PTS relative to the actual fitted period.
    """
    start, stop = np.searchsorted(ts, (target - 0.45 * period, target + 0.4 * period))
    window = obs[start:stop]
    if not window or window[0].backlight not in levels:
        return None
    state = window[0].backlight
    if any(o.backlight != state or not _usable(o) for o in window):
        return None
    t = (ts[start:stop] - target) / period
    mid = t <= 0.1
    if mid.sum() < 3 or np.ptp(t[mid]) < 0.22 or np.diff(t).max() > 0.22:
        return None
    low, span = levels[state]
    values = (np.asarray([o.contrasts for o in window]) - low) / span
    x = values[mid]
    mean, rate = _trend(t[mid], x)
    drop = x[0] - x[-1]
    projected = mean + 0.7 * np.where((drop > 0.10) & (rate < 0), rate, 0)
    late = t >= -0.1
    if late.sum() >= 3:
        tail, second_rate = _trend(t[late], values[late])
        fading = (rate < -0.07) & (second_rate < -0.25) & (tail < mean)
        projected = np.where(fading, np.minimum(projected, tail + 0.5 * second_rate), projected)
    projected = np.clip(projected, 0, 1)
    distance = np.sqrt(np.mean((projected[:, None] - patterns) ** 2, axis=2))
    distance[-3:, 10] = np.inf
    best, runner = np.sort(distance, axis=1)[:, :2].T
    digits = distance.argmin(axis=1)
    active = patterns[digits].astype(bool)
    if (
        best.max() > 0.26
        or (runner - best).min() < 0.06
        or mean[active].min() < 0.52
        or (len(mean) == 4 and np.any(active[0] != (mean[0] >= 0.5)))
        or not np.any((drop > 0.12) & (mean > 0.35) & ~active)
    ):
        return None
    text = "".join(str(i) for i in digits if i < 10)
    return text[:-2] + "." + text[-2:], projected.round(3).tolist(), int(start), int(stop - 1)
