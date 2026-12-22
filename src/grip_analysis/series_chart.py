"""Inspect the original board samples and the selected equation on one time axis."""

import numpy as np
from matplotlib.figure import Figure
from PySide6.QtCore import Signal

from .plots import BLUE, FONT, ORANGE, TEAL, NavigableChart, style
from .protocol import ADC_MAX
from .single_fit import MAX_KG


class SeriesChart(NavigableChart):
    selected = Signal(int)

    def __init__(self, points, curve, duration_s):
        fig = Figure(figsize=(8.8, 4.3), dpi=100)
        super().__init__(fig)
        self.top, self.bottom = fig.subplots(2, sharex=True)
        self.axes = [self.top, self.bottom]
        self.bounds = (0, duration_s)
        fig.subplots_adjust(left=0.078, right=0.97, bottom=0.14, top=0.9, hspace=0.54)
        style(self.top, "실측 ADC" if FONT else "Measured ADC", BLUE)
        style(self.bottom, "악력 (kgf)" if FONT else "Force (kgf)", TEAL)
        self.bottom.set_xlabel(
            "보드 경과 시간 (초)" if FONT else "Time (s)", fontname=FONT, color="#516779"
        )
        self.times = np.asarray([p.elapsed_us for p in points]) / 1e6
        self.top.step(self.times, [p.adc for p in points], where="post", color=BLUE, lw=1.5)
        self.top.set_ylim(0, ADC_MAX)
        self.top.set_yticks([0, 256, 512, 768, ADC_MAX])
        self.bottom.set_ylim(0, MAX_KG)

        # None becomes NaN, breaking both traces at samples without an inverse.
        kgf = np.asarray([p.estimated_kgf for p in points], dtype=float)
        extrapolated = np.asarray([p.status == "extrapolated" for p in points], dtype=bool)
        self.bottom.plot(
            self.times,
            np.where(extrapolated, np.nan, kgf),
            color=TEAL,
            lw=1.6,
            marker=".",
            ms=2.4,
            label="추정" if FONT else "Estimate",
        )
        if extrapolated.any():
            self.bottom.plot(
                self.times,
                np.where(extrapolated, kgf, np.nan),
                color="#8153ab",
                lw=1.5,
                ls="--",
                marker=".",
                ms=2.4,
                label="외삽" if FONT else "Extrapolated",
            )
        peaks = [p for p in curve.used if p.t_adc_ms is not None and 0 <= p.kg <= MAX_KG]
        if peaks:
            self.bottom.plot(
                [p.t_adc_ms / 1000 for p in peaks],
                [p.kg for p in peaks],
                "o",
                color=ORANGE,
                ms=5,
                mec="white",
                mew=0.7,
                label="LCD 승인 최고값" if FONT else "Approved LCD peaks",
            )
        self.bottom.legend(
            loc="lower right",
            bbox_to_anchor=(1, 1.02),
            ncols=3,
            frameon=False,
            prop={"family": FONT, "size": 9} if FONT else None,
        )
        self.cursors = [
            ax.axvline(0, color="#516779", lw=1, ls=":", visible=False) for ax in self.axes
        ]
        self._index = None
        self.show_all()

    def _set_view(self, left, width):
        start, end = self.bounds
        width = min(end - start, max(self.minimum_span, width))
        left = max(start, min(end - width, left))
        self.top.set_xlim(left, left + width)
        self.range_changed.emit(left, left + width)
        self.draw_idle()

    def move(self, event):
        if self._press is not None:
            return super().move(event)
        if event.inaxes in self.axes and event.xdata is not None:
            self.pick(event)

    def pick(self, event):
        if not self.times.size:
            return
        index = int(np.abs(self.times - event.xdata).argmin())
        if index == self._index and event.name == "motion_notify_event":
            return
        self._index = index
        for line in self.cursors:
            line.set_xdata([self.times[index]] * 2)
            line.set_visible(True)
        self.selected.emit(index)
        self.draw_idle()
