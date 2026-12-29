"""Calibrate variable bars and estimate LCD persistence within one lighting state."""

from dataclasses import dataclass

import numpy as np

from .lcd import BACKLIGHT_ON


@dataclass(frozen=True)
class StrokeCalibration:
    mask: np.ndarray
    channels: np.ndarray
    brightness_check: np.ndarray
    color_weight: float


def _slow_decay(light, times, indices):
    """Measure fall speed near half contrast, across independently switching bars."""
    row, bar = np.where((light[:-1] >= 0.5) & (light[1:] < 0.5))
    center = (times[row] + times[row + 1]) / 2
    left = np.searchsorted(times, center - 0.030)
    right = np.searchsorted(times, center + 0.030) - 1
    before, after = light[left, bar], light[right, bar]
    dt = times[right] - times[left]
    reliable = (
        (before > 0.65)
        & (after < 0.42)
        & (dt >= 0.035)
        & (indices[right] - indices[left] == right - left)
    )
    # If a full-scale change at this slope would take about a refresh or
    # longer, bars from the preceding number can still look active.
    return reliable.sum() >= 6 and np.median((before - after)[reliable] / dt[reliable]) < 9


def _brightness_check(light, times, indices):
    """Check luminance separately. Residual dark bars can fade more slowly than colour."""
    check = light.copy()
    for i, end in enumerate(times):
        start = np.searchsorted(times, end - 0.075)
        if i - start < 2 or indices[i] - indices[start] != i - start:
            continue
        t = times[start : i + 1]
        if t[-1] - t[0] < 0.04 or np.diff(t).max() > 0.036:
            continue
        # Use only earlier, uninterrupted observations. Never project an
        # increasing stroke into existence or use colour to determine its level.
        dt = t - t.mean()
        slope = np.einsum("ijk,i->jk", light[start : i + 1], dt) / (dt @ dt)
        check[i] = np.maximum(0, light[i] + np.minimum(0, slope) * 0.080)
    return check


def calibrate_strokes(samples, frames, times, states, state, span):
    """Use two observed levels per bar only when both channels support the change."""
    if span[0] < 10 or span[1] < max(13, 0.5 * span[0]):
        return {}
    pool = np.flatnonzero(states == state)
    limit = np.clip(span[0] * 0.8, 26, 44)
    indices = np.array(
        [
            int(i)
            for i in pool
            if frames[i]["tracking_confidence"] >= 0.5
            and samples[i].saturation.max() <= 0.03
            and np.ptp(samples[i].background[:, :, 0], axis=1).max() <= limit
        ]
    )
    if len(indices) < max(40, 0.7 * len(pool)):
        return {}
    # The decimal and the possibly blank tens cell retain their absolute
    # contrast checks. A static bar cannot establish its own reference levels.
    values = np.stack([samples[i].contrast[:, :7] for i in indices])
    low, high = np.percentile(values, [4, 95], axis=0)
    mask = ((high - low > span * 0.35) & (high > np.maximum(6, span * 0.4))).all(axis=-1)
    covariance = (values - values.mean(axis=0)).prod(axis=-1).mean(axis=0)
    mask &= covariance > 0.4 * values.std(axis=0).prod(axis=-1)
    mask[:-3] = False
    dim = span[0] < 16 or span[1] < 18
    if not mask.any() or (dim and mask.sum() < 6):
        return {}
    # Bound the gain in case a recording contains only partially faded strokes.
    low = np.clip(low, -0.2 * span, 0.4 * span)
    high = np.clip(high, 0.52 * span, 1.32 * span)
    pts = np.asarray(times, dtype=float)[indices]
    channels = (values - low) / (high - low)
    slow = _slow_decay(channels[..., 0][:, mask], pts, indices)
    if state == BACKLIGHT_ON and not slow:
        return {}
    channels = np.clip(channels / (1.0 if slow else 0.9), 0, 1)
    check = _brightness_check(channels[..., 0], pts, indices)
    if slow:
        # Retain the observed colour. Limit the influence of the projected
        # brightness in the primary read, even when the slope is steep.
        channels[..., 0] += 0.5 * (check - channels[..., 0])
    weight = 0.5 if slow else 0.6
    return {
        int(i): StrokeCalibration(mask, channels[j], check[j], weight)
        for j, i in enumerate(indices)
    }
