"""Display rounded ADC predictions alongside the original observations."""

from math import ceil, floor

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import QSizePolicy

from .plots import BLUE, FONT, ORANGE, TEAL, NavigableChart
from .preview import predict
from .protocol import ADC_MAX
from .single_fit import MAX_KG, Response, bounded_kg


def _adc_steps(fit: Response, left: float, right: float):
    """Split a monotone response at each half-code, even in steep log regions."""
    start, stop = fit.kg(0), fit.kg(ADC_MAX)
    left = max(0, left, start if start is not None else 0)
    right = min(MAX_KG, right, stop if stop is not None else MAX_KG)
    if left >= right:
        return [], []

    xs, ys = [left], []
    for code in range(ADC_MAX):
        kg = fit.kg(code + 0.5)
        if kg is not None and left < kg <= right:
            # 'steps-post' holds this code from the preceding x up to kg.
            # Avoid evaluating the forward equation on a floating-point tie.
            ys.append(code)
            xs.append(kg)
    last = ys[-1] + 1 if ys else fit.adc((left + right) / 2)
    if last is None:
        return [], []
    ys.append(last)
    if xs[-1] < right:
        xs.append(right)
        ys.append(last)
    return xs, ys


class RelationChart(NavigableChart):
    chosen = Signal(float)
    navigated = Signal()
    restored = Signal()
    minimum_span = 0.05

    def __init__(self):
        super().__init__(Figure(figsize=(6, 3.5), dpi=100))
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setFocusPolicy(Qt.StrongFocus)
        self.ax = self.top = self.figure.add_subplot()
        self.axes = [self.ax]
        self.figure.subplots_adjust(left=0.133, right=0.95, bottom=0.185, top=0.96)
        self._markers = []
        self._manual = False
        self._free_adc = False
        self._query_kg = None
        self.right = MAX_KG
        self.curve = None
        self.setToolTip(
            "클릭으로 kgf 조회 · 휠로 확대/축소 · 드래그나 Shift + 휠로 이동\n"
            "그래프를 선택한 뒤 ← / →, + / −, Home 키로도 조작할 수 있습니다.\n"
            "추정 ADC는 정수로 반올림합니다. kgf 또는 ADC가 관측 범위를 벗어나면 점선입니다."
        )

    def draw_curve(self, curve, fit, model, predictions=()):
        self.reset_gesture()
        same_run = curve is self.curve
        xlim = self.ax.get_xlim()
        bottom, top = self.ax.get_ylim()
        if not same_run:
            self._manual = self._free_adc = False
            self._query_kg = None
            self.restored.emit()
        self.curve = curve
        self.fit = fit
        self._markers.clear()
        ax = self.ax
        ax.clear()
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=10, pad=6, colors="#516779")
        ax.set_axisbelow(True)
        ax.grid(color="#e0e9ee", lw=0.75)
        ax.set_xlabel("악력 (kgf)" if FONT else "kgf", fontname=FONT, color="#39566d")
        ax.set_ylabel("ADC", color="#39566d")
        self._set_adc(bottom, top - bottom)
        ax.ticklabel_format(axis="x", useOffset=False)

        lo, hi = fit.supported_kg()
        if lo >= hi:
            lo = hi = MAX_KG
        extra = "외삽" if FONT else "Extrapolated"
        for left, right, style in ((lo, hi, "-"), (0, lo, "--"), (hi, MAX_KG, "--")):
            xs, ys = _adc_steps(fit, left, right)
            if not xs:
                continue
            title = ("회귀식" if FONT else "Fit") if style == "-" else extra
            ax.step(xs, ys, where="post", ls=style, lw=2.1, color=TEAL, label=title)
            if style == "--":
                extra = "_nolegend_"
        ax.scatter(
            [p.kg for p in curve.used],
            [p.adc for p in curve.used],
            s=30,
            edgecolors="white",
            linewidths=0.65,
            color=ORANGE,
            zorder=3,
            label="승인 최고값" if FONT else "Peaks",
        )
        ignored = [p for p in curve.points if p.reason]
        if ignored:
            ax.scatter(
                [p.kg for p in ignored],
                [p.adc for p in ignored],
                marker="x",
                color="#8293a1",
                s=35,
                linewidths=1.4,
                label="계산 제외" if FONT else "Excluded",
            )
        xmax = max(p.kg for p in curve.points)
        if model and model["kind"] == "torch_history":
            # The same ADC can correspond to different histories, so do not connect points.
            pairs = [
                (kg, p.adc)
                for p, raw in zip(curve.points, predictions)
                if not p.reason and (kg := bounded_kg(raw)) is not None
            ]
            if pairs:
                xs, ys = zip(*pairs, strict=True)
                xmax = max(xmax, max(xs))
                ax.scatter(
                    xs,
                    ys,
                    marker="D",
                    facecolors="none",
                    edgecolors=BLUE,
                    linewidths=1.25,
                    s=38,
                    zorder=4,
                    label="시계열 추정" if FONT else "History",
                )
        elif model:
            # A saved calibration is defined in the reverse direction. Draw it
            # parametrically so that plateaus do not require a unique inverse.
            ys = range(max(0, ceil(model["low"])), min(ADC_MAX, floor(model["high"])) + 1)
            xs = [predict(model, y) for y in ys]
            if xs:
                xmax = max(xmax, max(xs))
                ax.step(
                    xs,
                    ys,
                    where="mid",
                    color=BLUE,
                    ls="-.",
                    lw=1.8,
                    label="비교 모델" if FONT else "Prior model",
                )
        ax.legend(
            loc="upper left",
            ncols=3 if model else 2,
            frameon=True,
            edgecolor="none",
            facecolor="white",
            framealpha=0.88,
            prop={"family": FONT, "size": 9} if FONT else None,
        )
        self.right = min(MAX_KG, max(self.minimum_span, xmax * 1.25))
        ax.set_xlim(xlim if same_run else (0, self.right))
        self.draw_idle()

    def _set_adc(self, bottom, height):
        height = min(ADC_MAX, max(5, height)) if self._free_adc else ADC_MAX
        bottom = min(ADC_MAX - height, max(0, bottom))
        if height == ADC_MAX:
            self.ax.set_yticks([0, 200, 400, 600, 800, ADC_MAX])
        else:
            self.ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        self.ax.set_ylim(bottom, bottom + height)

    def enable_adc_zoom(self, enabled):
        self._free_adc = enabled
        if enabled:
            self._fit_visible_adc()
        else:
            self._set_adc(0, ADC_MAX)
        self.draw_idle()

    def _fit_visible_adc(self):
        left, right = self.ax.get_xlim()
        points = [p for p in self.curve.points if left <= p.kg <= right]
        values = [p.adc for p in points]
        # In a narrow window the measured points can all lie off the fitted line.
        xs = [p.kg for p in points] or [left, right]
        if self._query_kg is not None and left <= self._query_kg <= right:
            xs.append(self._query_kg)
        values.extend(value for x in xs if (value := self.fit.adc(x)) is not None)
        if values:
            pad = max(8, (max(values) - min(values)) * 0.2)
            self._set_adc(min(values) - pad, max(values) - min(values) + 2 * pad)
        else:
            self._set_adc(0, ADC_MAX)

    def _apply_view(self, left, width):
        width = min(MAX_KG, max(self.minimum_span, width))
        left = min(MAX_KG - width, max(0, left))
        self.ax.set_xlim(left, left + width)
        self.range_changed.emit(left, left + width)
        self.draw_idle()

    def _set_view(self, left, width):
        self._manual = True
        self.navigated.emit()
        self._apply_view(left, width)

    def _drag_view(self, left, width, bottom, height):
        if self._free_adc:
            self._set_adc(bottom, height)
        self._set_view(left, width)

    def zoom(self, factor, x=None, center=False, *, y=None):
        if self._free_adc:
            bottom, top = self.ax.get_ylim()
            if y is None:
                y = (bottom + top) / 2
            height = max(5, min(ADC_MAX, (top - bottom) * factor))
            self._set_adc(y - height * (y - bottom) / (top - bottom), height)
        super().zoom(factor, x, center)

    def show_all(self):
        self._manual = self._free_adc = False
        self.restored.emit()
        self._set_adc(0, ADC_MAX)
        self.focus_query(False)

    def focus_query(self, focused):
        self._manual = False
        if focused and self._query_kg is not None:
            width = max(self.minimum_span, self.right / 6)
            self._apply_view(self._query_kg - width / 2, width)
            if self._free_adc:
                self._fit_visible_adc()
        else:
            self._apply_view(0, max(self.right, (self._query_kg or 0) * 1.08))

    def keyPressEvent(self, event):
        if event.modifiers() & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier):
            return super().keyPressEvent(event)
        key = event.key()
        if key in (Qt.Key_Plus, Qt.Key_Equal, Qt.Key_Minus):
            self.zoom(1.6 if key == Qt.Key_Minus else 0.625)
        elif key in (Qt.Key_Left, Qt.Key_Right):
            a, b = self.ax.get_xlim()
            self.pan_to(a + (b - a) * (-0.2 if key == Qt.Key_Left else 0.2))
        elif key in (Qt.Key_Home, Qt.Key_0):
            self.show_all()
        else:
            return super().keyPressEvent(event)
        event.accept()

    def event(self, event):
        if event.type() == QEvent.NativeGesture and event.gestureType() == Qt.ZoomNativeGesture:
            pos = self.mouseEventCoords(event)
            if self.ax.bbox.contains(*pos):
                x, y = self.ax.transData.inverted().transform(pos)
                self.zoom(1 / max(0.1, 1 + event.value()), x, y=y)
                event.accept()
                return True
        return super().event(event)

    def show_query(self, adc, kg, other, focused, *, redrawing=False):
        for artist in self._markers:
            artist.remove()
        self._markers.clear()
        self._query_kg = kg if kg is not None and kg <= MAX_KG else None
        if not self._manual:
            self.focus_query(focused)
        elif not redrawing and self._query_kg is not None:
            left, right = self.ax.get_xlim()
            if not left <= kg <= right:
                self._apply_view(kg - (right - left) / 2, right - left)
        if self._query_kg is not None:
            self._markers.append(self.ax.axvline(kg, ls=":", lw=1.1, color="#546e80"))
        if adc is not None:
            bottom, top = self.ax.get_ylim()
            if self._free_adc and not redrawing and not bottom <= adc <= top:
                self._set_adc(adc - (top - bottom) / 2, top - bottom)
            self._markers.append(self.ax.axhline(adc, ls=":", lw=1.1, color="#546e80"))
            for value, color in ((other, BLUE), (kg, TEAL)):
                if value is not None and value <= MAX_KG:
                    self._markers.extend(
                        self.ax.plot(value, adc, "o", mfc="white", mec=color, mew=2, ms=8, zorder=4)
                    )
        self.draw_idle()

    def pick(self, event):
        if self.curve is None or event.inaxes is not self.ax or event.button != 1:
            return

        def distance(point):
            px, py = self.ax.transData.transform((point.kg, point.adc))
            return (px - event.x) ** 2 + (py - event.y) ** 2

        visible = (p for p in self.curve.points if self.ax.viewLim.contains(p.kg, p.adc))
        point = min(visible, key=distance, default=None)
        if point and distance(point) <= (6 * self.device_pixel_ratio) ** 2:
            self.chosen.emit(point.kg)
        else:
            self.chosen.emit(round(event.xdata, 2))
