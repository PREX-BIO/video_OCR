"""Read-only ADC–kg comparison for one run, independent of batch training."""

from dataclasses import dataclass
from itertools import groupby
from math import isfinite
from statistics import StatisticsError, correlation

import numpy as np

from .alignment import match, quality, window


@dataclass(frozen=True)
class Point:
    reading_id: str
    adc: float
    kg: float
    reason: str = ""
    t_adc_ms: float | None = None


@dataclass(frozen=True)
class Curve:
    points: tuple[Point, ...]
    used: tuple[Point, ...]
    x: tuple[float, ...]
    y: tuple[float, ...]
    r: float | None

    def predict(self, adc: float | None) -> float | None:
        if adc is None or not self.x[0] <= adc <= self.x[-1]:
            return None
        return float(np.interp(adc, self.x, self.y))


def _knots(used):
    """Pool adjacent decreasing means, weighting each ADC by its observation count."""
    x, pools = [], []
    ordered = sorted(used, key=lambda p: p.adc)
    for adc, group in groupby(ordered, key=lambda p: p.adc):
        x.append(adc)
        values = [p.kg for p in group]
        total, weight, width = sum(values), len(values), 1
        while pools and pools[-1][0] / pools[-1][1] > total / weight:
            prev_total, prev_weight, prev_width = pools.pop()
            total += prev_total
            weight += prev_weight
            width += prev_width
        pools.append((total, weight, width))
    y = tuple(total / weight for total, weight, width in pools for _ in range(width))
    return tuple(x), y


def build_curve(run, samples, analysis) -> Curve:
    if not run or not run.complete or run.status not in ("complete", "review") or not samples:
        raise ValueError("ADC 수집이 완료된 측정 회차를 선택하세요.")
    if not analysis or not analysis.sync.aligned(run):
        raise ValueError("영상 정렬에서 LED 점등과 소등 시각을 지정하세요.")

    points = []
    times = [s.elapsed_us for s in samples]
    for pair in match(run, samples, analysis):
        if not (pair.approved and pair.peak and pair.source == "lcd"):
            continue
        if pair.adc is None or not isfinite(pair.adc):
            continue
        # Run-wide timing warnings are separate from individual ADC window quality.
        issues = quality(window(times, samples, pair.t_adc_ms))
        points.append(
            Point(pair.reading_id, pair.adc, pair.approved_kg, " / ".join(issues), pair.t_adc_ms)
        )

    used = tuple(p for p in points if not p.reason)
    x, y = _knots(used)
    if len(x) < 2:
        raise ValueError("서로 다른 ADC 값이 있는 승인된 상승점이 2개 이상 필요합니다.")
    try:
        r = correlation([p.adc for p in used], [p.kg for p in used])
    except StatisticsError:
        r = None
    return Curve(tuple(points), used, x, y, r)
