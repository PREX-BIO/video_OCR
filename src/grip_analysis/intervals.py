"""Display-only time bins for comparing the held LCD number with the ADC trace."""

from bisect import bisect_left
from dataclasses import dataclass
from itertools import pairwise
from math import isfinite
from statistics import median

from .alignment import board_time
from .ocr import DEFAULT_PERIOD


@dataclass(frozen=True)
class IntervalPoint:
    x: float
    kg: float
    reading_id: str
    low: int
    high: int
    adc: float
    hold_low: int
    hold_high: int
    start: float
    end: float
    hold_start: float
    hold_end: float


def _spans(run, analysis, pairs):
    """Yield half-open board-time spans (µs). Stop at the first break in evidence."""
    sync = analysis.sync
    frames = {r["frame"]: r for r in analysis.frames if "frame" in r}
    times = {
        i: r["seconds"]
        for i, r in frames.items()
        if isinstance(r.get("seconds"), (float, int)) and isfinite(r["seconds"])
    }
    deltas = [b - a for a, b in pairwise(times.values()) if b > a]
    cadence = median(deltas) if deltas else 0
    period = sync.period or DEFAULT_PERIOD
    for index, p in enumerate(pairs):
        if not p.approved or p.source != "lcd" or p.approved_kg is None or p.t_adc_ms is None:
            continue
        next_pair = pairs[index + 1] if index + 1 < len(pairs) else None
        if run.synthetic and not frames:
            # DemoMovie displays each synthetic value for a cycle centred on the reading.
            start, end = p.t_read - period / 2, p.t_read + period / 2
        else:
            start = end = p.t_read
            i = p.frame
            if i not in times or abs(times[i] - start) > 1e-6:
                continue
            while i in times and (not next_pair or i < next_pair.frame):
                row = frames[i]
                if row.get("margin") or not sync.t_on <= times[i] < sync.t_off:
                    break
                # A manual correction applies at the anchor. Never propagate it
                # through a conflicting, unreadable or ghosted next frame.
                if i != p.frame and (
                    row.get("kg") != p.approved_kg
                    or row.get("warning")
                    or any("잔상" in flag for flag in row.get("flags", ()))
                ):
                    break
                following = times.get(i + 1)
                if following is None or not 0 < following - times[i] <= min(1.8 * cadence, period):
                    end = times[i] + min(cadence, period)
                    break
                end = following
                i += 1
            if next_pair:
                end = min(end, next_pair.t_read)
        start_us = round(board_time(run, sync, max(start, sync.t_on))[1] * 1000)
        end_us = round(board_time(run, sync, min(end, sync.t_off))[1] * 1000)
        if end_us > max(start_us, 0):
            yield p, max(start_us, 0), min(end_us, run.led_us)


def interval_points(run, samples, analysis, pairs, step_ms=100) -> list[IntervalPoint]:
    """Sample at fixed bin centres. Neither approvals nor calibration pairs are created."""
    if not isinstance(step_ms, int) or step_ms <= 0:
        raise ValueError("구간 간격은 양의 정수 밀리초로 지정하세요.")
    if not run or not samples or not analysis.sync.aligned(run):
        return []
    times = [s.elapsed_us for s in samples]
    step = step_ms * 1000
    points = []
    for p, start, end in _spans(run, analysis, pairs):
        first, last = bisect_left(times, start), bisect_left(times, end)
        held = [s.adc for s in samples[first:last]]
        if not held:
            continue
        low, high = min(held), max(held)
        # Anchor the grid to board zero, even after zooming or editing a reading.
        for left in range(start // step * step, end, step):
            centre = left + step // 2
            if not start <= centre < end:
                continue
            lo, hi = max(left, start), min(left + step, end)
            a, b = bisect_left(times, lo), bisect_left(times, hi)
            values = [s.adc for s in samples[a:b]]
            if values:
                points.append(
                    IntervalPoint(
                        centre / 1e6,
                        p.approved_kg,
                        p.reading_id,
                        min(values),
                        max(values),
                        median(values),
                        low,
                        high,
                        lo / 1e6,
                        hi / 1e6,
                        start / 1e6,
                        end / 1e6,
                    )
                )
    return points
