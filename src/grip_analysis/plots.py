from matplotlib import font_manager
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal

from .protocol import ADC_MAX, DURATION_S

BLUE = "#1565ae"
ORANGE = "#c75219"
TEAL = "#007d70"
INTERVAL = "#007dad"
FONT = next(
    (
        f.name
        for f in font_manager.fontManager.ttflist
        if f.name in {"Apple SD Gothic Neo", "AppleGothic", "Noto Sans CJK KR", "Malgun Gothic"}
    ),
    None,
)


def style(ax, title, color):
    ax.grid(color="#e0e9ee", lw=0.75)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=9, pad=6, colors="#516779")
    ax.set_title(title, loc="left", fontsize=11, color=color, fontname=FONT, pad=12)
    ax.set_axisbelow(True)


class NavigableChart(FigureCanvasQTAgg):
    """Wheel, trackpad and click-versus-drag handling shared by the review and fit plots."""

    range_changed = Signal(float, float)
    minimum_span = 0.2

    def __init__(self, fig, *, live=False):
        super().__init__(fig)
        self.live = live
        self.reset_gesture()
        if not live:
            self.mpl_connect("button_press_event", self.press)
            self.mpl_connect("button_release_event", self.release)
        self.mpl_connect("scroll_event", self.scroll)
        self.mpl_connect("motion_notify_event", self.move)

    def reset_gesture(self):
        self._press = None
        self._dragging = False
        self._horizontal = None
        self.unsetCursor()

    def move(self, event):
        if self._press is not None:
            self._drag(event)

    def pan_to(self, left):
        a, b = self.top.get_xlim()
        self._set_view(left, b - a)

    def show_all(self):
        start, end = self.bounds
        self._set_view(start, end - start)

    def zoom(self, factor, x=None, center=False, *, y=None):
        a, b = self.top.get_xlim()
        if x is None:
            x = (a + b) / 2
        width = max(self.minimum_span, (b - a) * factor)
        part = 0.5 if center else (x - a) / (b - a)
        self._set_view(x - width * part, width)

    def wheelEvent(self, event):
        # QtAgg forwards only vertical wheel deltas. Read both axes before conversion.
        if self.live:
            return super().wheelEvent(event)
        if event.phase() in (Qt.ScrollBegin, Qt.ScrollEnd, Qt.NoScrollPhase):
            self._horizontal = None
        pixels = not event.pixelDelta().isNull()
        delta = event.pixelDelta() if pixels else event.angleDelta()
        if delta.isNull():
            return
        shifted = bool(event.modifiers() & Qt.ShiftModifier)
        if self._horizontal is None:
            # Keep the axis for the gesture so small diagonal movements do not zoom.
            self._horizontal = abs(delta.x()) > abs(delta.y())
        if not shifted and not self._horizontal:
            return super().wheelEvent(event)
        if self.inaxes(self.mouseEventCoords(event)) not in self.axes:
            event.ignore()
            return
        dx = delta.y() if shifted and abs(delta.y()) > abs(delta.x()) else delta.x()
        if dx:
            a, b = self.top.get_xlim()
            # A trackpad pixel follows the finger. A mouse notch moves 1/5 of the view.
            fraction = dx * self.device_pixel_ratio / self.top.bbox.width if pixels else dx / 600
            self.pan_to(a - fraction * (b - a))
        event.accept()

    def scroll(self, event):
        if event.inaxes not in self.axes or event.xdata is None or not event.step:
            return
        steps = event.step
        if event.guiEvent is not None and not event.guiEvent.pixelDelta().isNull():
            steps /= 60
        self.zoom(0.75 ** max(-6, min(6, steps)), event.xdata, y=event.ydata)

    def press(self, event):
        if event.button == 1 and event.inaxes in self.axes:
            self._press = (event.x, event.y, *self.top.get_xlim(), *self.top.get_ylim())
            self._dragging = False

    def _drag(self, event):
        x, y, left, right, bottom, top = self._press
        dx = event.x - x
        if not self._dragging:
            if max(abs(dx), abs(event.y - y)) < 4 * self.device_pixel_ratio:
                return
            self._dragging = True
            self.setCursor(Qt.ClosedHandCursor)
        # Use the original pixel anchor, as xdata changes under the pointer while panning.
        width = right - left
        self._drag_view(
            left - dx * width / self.top.bbox.width,
            width,
            bottom - (event.y - y) * (top - bottom) / self.top.bbox.height,
            top - bottom,
        )

    def _drag_view(self, left, width, bottom, height):
        self._set_view(left, width)

    def release(self, event):
        if self._press is None or event.button != 1:
            return
        self._drag(event)
        self._press = None
        if self._dragging:
            self._dragging = False
            self.unsetCursor()
        elif event.inaxes in self.axes and event.xdata is not None:
            self.pick(event)


class Charts(NavigableChart):
    picked = Signal(int)
    interval_changed = Signal(object)

    def __init__(self, live=False):
        fig = Figure(figsize=(6, 4), dpi=100)
        super().__init__(fig, live=live)
        self.top = fig.add_subplot(111 if live else 211)
        self.axes = [self.top]
        if not live:
            self.bottom = fig.add_subplot(212, sharex=self.top)
            self.axes.append(self.bottom)
        # The review canvas shares its height with the chronological overview.
        fig.subplots_adjust(
            left=0.085, right=0.96, bottom=0.12 if live else 0.18, top=0.88, hspace=0.5
        )
        self.targets = []
        self.intervals = []
        self._interval_marks = []
        self._interval_detail = []
        self._preview = self._pinned = None
        self.cursors = []
        self.highlights = []
        self.bounds = (0, DURATION_S)
        self._cursor_fraction = None
        self.mpl_connect("figure_leave_event", self.move)
        self.render([], [])

    def render(self, samples, pairs, limits=None, *, duration_s=DURATION_S, pending=()):
        self.bounds = (0, duration_s)
        self.intervals = []
        self._interval_marks.clear()
        self._interval_detail.clear()
        self._preview = self._pinned = None
        self._cursor_fraction = None
        self.reset_gesture()
        self.highlights.clear()
        self.targets = [
            (i, p.t_adc_ms / 1000, p)
            for i, p in enumerate(pairs)
            if p.peak and p.t_adc_ms is not None and p.adc is not None
        ]
        self.pending = [
            (i, p.t_adc_ms / 1000, p)
            for i, p in enumerate(pairs)
            if p.reading_id in pending and p.t_adc_ms is not None and p.adc is not None
        ]
        for ax in self.axes:
            ax.clear()
        style(self.top, "센서 ADC" if FONT else "ADC", BLUE)
        (self.trace,) = self.top.plot(
            [s.elapsed_us / 1e6 for s in samples], [s.adc for s in samples], lw=1.35, color=BLUE
        )
        self.top.margins(y=0.15)
        if self.live:
            self.top.set_ylim(0, ADC_MAX)
        else:
            self.top.tick_params(labelbottom=False)
            style(self.bottom, "악력계 표시값  (kg)" if FONT else "LCD  (kg)", ORANGE)
            xs = [x for i, x, p in self.targets]
            ys = [p.approved_kg for i, x, p in self.targets]
            self.bottom.vlines(xs, 0, ys, color=ORANGE, lw=1.4)
            self.bottom.plot(xs, ys, "o", ms=5, color=ORANGE)
            if self.pending:
                # Unknown digits have a time but no kg. Draw them on the ADC trace.
                self.top.plot(
                    [x for _, x, _ in self.pending],
                    [p.adc for _, _, p in self.pending],
                    "D",
                    ms=5,
                    mec="#b5620d",
                    mfc="white",
                    mew=1.3,
                    label="확인 필요" if FONT else "Review",
                )
                self.top.legend(
                    loc="upper left",
                    frameon=False,
                    prop={"family": FONT, "size": 9} if FONT else None,
                )
            self._peak_limit = max(ys, default=1) * 1.16
            self.bottom.set_ylim(0, self._peak_limit)
        self.axes[-1].set_xlabel(
            "보드 경과 시간 (초)" if FONT else "Time (s)", fontname=FONT, color="#516779"
        )
        self.cursors = [
            ax.axvline(0, color=TEAL, alpha=0.65, ls=":", visible=False) for ax in self.axes
        ]
        a, b = limits or self.bounds
        self._set_view(a, b - a)

    def set_intervals(self, points):
        """Change the display layer without rebuilding the editable targets or the view."""
        self._pinned = None
        self._inspect(None)
        for artist in self._interval_marks:
            artist.remove()
        self._interval_marks.clear()
        self.intervals = points
        if points:
            xs = [p.x for p in points]
            ys = [p.kg for p in points]
            stems = self.bottom.vlines(xs, 0, ys, color="#75bbd6", lw=1.1, zorder=0.9)
            (dots,) = self.bottom.plot(
                xs, ys, "o", ms=4.4, mec=INTERVAL, mfc="white", mew=1.2, zorder=1.8
            )
            self._interval_marks.extend((stems, dots))
        self._fit_lcd()
        self.draw_idle()

    def _fit_lcd(self):
        if not self.intervals:
            self.bottom.set_ylim(0, self._peak_limit)
            return
        a, b = self.bottom.get_xlim()
        visible = [p.kg for p in self.intervals if a <= p.x <= b]
        visible.extend(p.approved_kg for _, x, p in self.targets if a <= x <= b)
        height = max(1.0, max(visible, default=0) * 1.16)
        self.bottom.set_ylim(-0.055 * height, height)

    def _interval_at(self, event):
        # A pinned bin also draws a blue median on the ADC trace. Clicking
        # that marker should release it, not select the nearest editable point.
        if self._pinned and event.inaxes is self.top:
            x, y = self.top.transData.transform((self._pinned.x, self._pinned.adc))
            if max(abs(event.x - x), abs(event.y - y)) <= 5 * self.device_pixel_ratio:
                return self._pinned
        if not self.intervals or event.inaxes is not self.bottom or event.xdata is None:
            return None
        x = event.xdata
        point = min(self.intervals, key=lambda p: abs(p.x - x))
        a, b = self.bottom.get_xlim()
        tolerance = 6 * self.device_pixel_ratio * (b - a) / self.bottom.bbox.width
        if not a <= point.x <= b or abs(point.x - x) > tolerance:
            return None
        # If two stems nearly coincide the nearer one wins. Exact ties stay editable.
        if any(abs(t - x) <= abs(point.x - x) for _, t, _ in self.targets):
            return None
        return point

    def _inspect(self, point):
        if point is self._preview:
            return
        self._preview = point
        for artist in self._interval_detail:
            artist.remove()
        self._interval_detail.clear()
        if point:
            for axis in self.axes:
                self._interval_detail.append(
                    axis.axvspan(point.start, point.end, color="#90d4f1", alpha=0.32, zorder=0.5)
                )
            self._interval_detail.append(
                self.top.vlines(point.x, point.low, point.high, color=INTERVAL, lw=2.3)
            )
            for axis, y in [(self.top, point.adc), (self.bottom, point.kg)]:
                self._interval_detail.extend(
                    axis.plot(point.x, y, "o", ms=7, mec=INTERVAL, mfc="white", mew=2, zorder=4)
                )
        self.interval_changed.emit(point)
        self.draw_idle()

    def fit_visible(self):
        if self.live:
            return
        if self.intervals:
            self._fit_lcd()
        a, b = self.top.get_xlim()
        points = [y for x, y in zip(*self.trace.get_data(), strict=True) if a <= x <= b]
        if points:
            pad = max(5, (max(points) - min(points)) * 0.18)
            self.top.set_ylim(min(points) - pad, max(points) + pad)

    def select(self, pair):
        self._pinned = None
        self._inspect(None)
        for artist in self.highlights:
            artist.remove()
        self.highlights.clear()
        if pair.t_adc_ms is not None and pair.adc is not None:
            x = pair.t_adc_ms / 1000
            a, b = self.top.get_xlim()
            if not a <= x <= b:
                self.zoom(1, x, center=True)
            for ax in self.axes:
                self.highlights.extend(
                    [
                        ax.axvspan(x - 0.05, x + 0.05, color="#c7efe6", alpha=0.7, zorder=0),
                        ax.axvline(x, color=TEAL, ls="--", lw=0.9),
                    ]
                )
            for ax, y, c in [(self.top, pair.adc, BLUE), (self.bottom, pair.approved_kg, ORANGE)]:
                if y is not None and (ax == self.top or pair.peak):
                    self.highlights.extend(ax.plot(x, y, "o", ms=9, mec=c, mfc="white", mew=2))
        self.draw_idle()

    def _set_view(self, left, width):
        start, end = self.bounds
        width = min(end - start, max(self.minimum_span, width))
        left = max(start, min(end - width, left))
        self.top.set_xlim(left, left + width)
        if self._preview and not left <= self._preview.x <= left + width:
            self._pinned = None
            self._inspect(None)
        self.fit_visible()
        self._update_cursor()
        self.range_changed.emit(left, left + width)
        self.draw_idle()

    def pick(self, event):
        if point := self._interval_at(event):
            self._pinned = None if point is self._pinned else point
            self._inspect(self._pinned)
            return
        a, b = self.top.get_xlim()
        targets = self.targets + self.pending if event.inaxes is self.top else self.targets
        visible = [t for t in targets if a <= t[1] <= b]
        if visible:
            self.picked.emit(min(visible, key=lambda t: abs(t[1] - event.xdata))[0])

    def move(self, event):
        self._cursor_fraction = None
        if event.name != "figure_leave_event":
            if event.inaxes in self.axes:
                self._cursor_fraction = (event.x - self.top.bbox.x0) / self.top.bbox.width
            super().move(event)
        if self.intervals and not self._pinned:
            self._inspect(
                None
                if self._dragging or event.name == "figure_leave_event"
                else self._interval_at(event)
            )
        self._update_cursor()
        self.draw_idle()

    def _update_cursor(self):
        a, b = self.top.get_xlim()
        for line in self.cursors:
            line.set_visible(self._cursor_fraction is not None)
            if self._cursor_fraction is not None:
                x = a + self._cursor_fraction * (b - a)
                line.set_xdata([x, x])
