"""Interactive inspection of saved calibrations and their time-domain estimates."""

from math import ceil, floor

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QSizePolicy

from .plots import BLUE, FONT, ORANGE, TEAL, NavigableChart, style
from .preview import predict
from .protocol import ADC_MAX
from .single_fit import MAX_KG, bounded_kg, round_adc
from .single_plot import RelationChart


def _layout(chart, parent, right):
    if parent is not None:
        chart.setParent(parent)
    chart.setMinimumSize(300, 175)
    chart.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
    chart.setFocusPolicy(Qt.StrongFocus)

    chart.mpl_connect("resize_event", lambda event: _legend(event.canvas.axes, right))


def _legend(axes, right):
    # Keep space for labels as well as a wrapped legend in narrow preview panes.
    ax = axes[0]
    handles = [h for a in axes for h in a.get_legend_handles_labels()[0]]
    w, h = np.maximum(ax.figure.get_size_inches() * 100, [220, 150])
    compact = w < 575
    ncols = min(len(handles), max(3, int((w - 62) // (85 if compact else 100))))
    top = 36 + 19 * ((len(handles) - 1) // ncols) if handles else 36
    ax.figure.subplots_adjust(left=72 / w, right=1 - right / w, bottom=48 / h, top=1 - top / h)
    if handles:
        ax.legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(0, 1.02),
            borderaxespad=0,
            borderpad=0.2,
            handlelength=1.3 if compact else 1.7,
            handletextpad=0.4,
            columnspacing=0.7 if compact else 1.1,
            ncols=ncols,
            frameon=False,
            prop={"family": FONT or "sans-serif", "size": 8 if compact else 9},
        )


class ModelPlot(RelationChart):
    """Show ADC → kgf parametrically, without assuming an invertible response."""

    adc_chosen = Signal(float)
    point_chosen = Signal(int)

    def __init__(self, parent=None):
        super().__init__()
        _layout(self, parent, right=24)
        self.setAccessibleName("선택 모델의 악력과 ADC 관계")
        self.clear()

    def clear(self):
        self.reset_gesture()
        self._markers.clear()
        self._manual = self._free_adc = False
        self._query_kg = None
        self._coords = []
        self._history = None
        self.right = MAX_KG
        self.ax.clear()
        self.ax.set_axis_off()
        self.draw_idle()

    def _line(self, model, *, reference=False):
        # Preserve ADC order for non-monotonic models and vertical plateaus.
        codes = np.arange(max(0, ceil(model["low"])), min(ADC_MAX, floor(model["high"])) + 1)
        force = [bounded_kg(predict(model, adc)) for adc in codes]
        self._coords.extend(
            (kg, adc) for kg, adc in zip(force, codes, strict=True) if kg is not None
        )
        self.ax.plot(
            force,
            codes,
            color=BLUE if reference else TEAL,
            ls="--" if reference else "-",
            lw=1.65 if reference else 2.4,
            zorder=2 if reference else 3,
            label=("로그 회귀" if FONT else "Log")
            if reference
            else ("모델 추정" if FONT else "Model"),
        )

    def draw_relation(self, model, points, *, compare=None):
        self.clear()
        ax = self.ax
        ax.set_axis_on()
        style(ax, "", TEAL)
        ax.set_xlabel("악력 (kgf)" if FONT else "kgf", fontname=FONT, color="#39566d")
        ax.set_ylabel("ADC", color="#39566d")
        ax.ticklabel_format(axis="x", useOffset=False)
        action = "실측점 또는 추정점 선택" if model["kind"] == "torch_history" else "ADC 조회"
        self.setToolTip(
            f"클릭으로 {action} · 휠로 확대/축소 · 드래그 또는 Shift + 휠로 이동\n"
            "← / → 이동 · + / − 확대·축소 · Home 전체 보기"
        )
        if model["kind"] == "torch_history":
            # An ADC can correspond to several histories and hence several predictions.
            if curve := model.get("ordered_curve"):
                ax.plot(
                    [bounded_kg(y) for y in curve["y"]],
                    curve["x"],
                    color="#0a5855",
                    lw=1.7,
                    label="단조 기준선" if FONT else "Monotone curve",
                    zorder=1.5,
                )
                self._coords.extend(
                    (kg, adc)
                    for kg, adc in zip(curve["y"], curve["x"], strict=True)
                    if bounded_kg(kg) is not None
                )
            self._history = [
                (i, p[key], p["adc"])
                for i, p in enumerate(points)
                for key in ("predicted", "kg")
                if bounded_kg(p.get(key)) is not None
            ]
            coords = [
                (p["predicted"], p["adc"])
                for p in points
                if bounded_kg(p.get("predicted")) is not None
            ]
            self._coords.extend(coords)
            if coords:
                ax.scatter(
                    *zip(*coords, strict=True),
                    s=20,
                    marker="D",
                    color=TEAL,
                    alpha=0.8,
                    linewidth=0,
                    label="시계열 추정" if FONT else "History",
                    zorder=2,
                )
        else:
            self._line(model)
        if compare and model["kind"] != "log":
            self._line(compare, reference=True)

        for role, marker, color, name in (
            ("train", "o", ORANGE, "학습 실측" if FONT else "Train"),
            ("validation", "^", "#8857b8", "검증 실측" if FONT else "Validation"),
            ("test", "s", "#254763", "시험 실측" if FONT else "Test"),
            ("unused", "X", "#66788a", "미사용" if FONT else "Unused"),
        ):
            coords = [
                (p["kg"], p["adc"])
                for p in points
                if p.get("role", "train") == role and bounded_kg(p["kg"]) is not None
            ]
            if coords:
                self._coords.extend(coords)
                ax.scatter(
                    *zip(*coords, strict=True),
                    s=21 if role == "train" else 32,
                    marker=marker,
                    edgecolor="white",
                    linewidth=0.4,
                    color=color,
                    alpha=0.58 if role == "train" else 0.95,
                    label=name,
                    zorder=1 if role == "train" else 2,
                )
        _legend(self.axes, 24)
        maximum = max((x for x, _ in self._coords), default=MAX_KG)
        self.right = min(MAX_KG, max(self.minimum_span, maximum * 1.08))
        self.show_all()

    def _fit_visible_adc(self):
        left, right = self.ax.get_xlim()
        codes = [adc for kg, adc in self._coords if left <= kg <= right]
        if codes:
            margin = max(10, (max(codes) - min(codes)) * 0.1)
            self._set_adc(min(codes) - margin, max(codes) - min(codes) + 2 * margin)

    def mark(self, adc, kg, observed=None):
        kg, observed = bounded_kg(kg), bounded_kg(observed)
        self.show_query(adc, kg, None, False)
        if adc is not None and observed is not None:
            # Show the residual only for the selected history, never connect
            # neighbouring observations from unrelated points in time.
            end = kg if kg is not None else observed
            self._markers.extend(
                self.ax.plot(
                    [observed, end],
                    [adc, adc],
                    color=ORANGE,
                    lw=1.6,
                    zorder=3.5,
                    marker="o",
                    markevery=[0],
                    mfc="white",
                    mec=ORANGE,
                    mew=1.8,
                    ms=9,
                )
            )
            self.draw_idle()

    def pick(self, event):
        if event.inaxes is not self.ax or event.ydata is None:
            return
        if self._history is None:
            self.adc_chosen.emit(round_adc(event.ydata))
            return

        def distance(entry):
            px, py = self.ax.transData.transform(entry[1:])
            return (px - event.x) ** 2 + (py - event.y) ** 2

        visible = (p for p in self._history if self.ax.viewLim.contains(*p[1:]))
        point = min(visible, key=distance, default=None)
        if point:
            self.point_chosen.emit(point[0])


class TimelinePlot(NavigableChart):
    """Estimated force, measured LCD peaks, raw and input ADC on one board clock."""

    time_chosen = Signal(float)
    minimum_span = 0.1

    def __init__(self, parent=None):
        super().__init__(Figure(figsize=(6, 3.5), dpi=100))
        self.ax = self.top = self.figure.add_subplot()
        self.adc_ax = self.ax.twinx()
        self.axes = [self.ax, self.adc_ax]
        _layout(self, parent, right=70)
        self.setAccessibleName("경과 시간별 모델 추정 악력, 원본 ADC와 입력 ADC 중앙값")
        self.setToolTip(
            "입력 ADC는 시간창 중앙값입니다. 단조 제약은 이 값을 기준으로 적용됩니다.\n"
            "클릭으로 시각 선택 · 휠로 확대/축소 · 드래그 또는 Shift + 휠로 이동\n"
            "← / → 이동 · + / − 확대·축소 · Home 전체 보기"
        )
        self.clear()

    def clear(self):
        self.bounds = (0, 1)
        self.reset_gesture()
        self._cursor = None
        for a in self.axes:
            a.clear()
            a.set_axis_off()
        self.draw_idle()

    def draw_timeline(self, series):
        self.clear()
        if not series:
            return
        ax, adc = self.axes
        ax.set_axis_on()
        adc.set_axis_on()
        style(ax, "", TEAL)
        adc.spines[:].set_visible(False)
        adc.yaxis.set_label_position("right")
        adc.tick_params(length=0, labelsize=9, pad=6, colors=BLUE)
        adc.set_ylabel("ADC", color=BLUE)
        ax.tick_params(axis="y", colors=TEAL)
        ax.set_ylabel("kgf", color=TEAL)
        ax.set_xlabel("보드 경과 시간 (초)" if FONT else "Time (s)", fontname=FONT, color="#39566d")

        ts = [p["time"] for p in series]
        values = [bounded_kg(p["predicted"]) for p in series]
        ax.plot(
            ts,
            np.asarray(values, dtype=float),
            lw=2,
            marker=".",
            ms=2.4,
            color=TEAL,
            label="모델 추정" if FONT else "Estimate",
        )
        peaks = [
            (p["time"], p["observed"]) for p in series if bounded_kg(p.get("observed")) is not None
        ]
        if peaks:
            ax.scatter(
                *zip(*peaks, strict=True),
                color=ORANGE,
                s=23,
                edgecolor="white",
                lw=0.5,
                zorder=4,
                label="승인값" if FONT else "Approved",
            )
        adc.step(
            ts,
            [p["adc"] for p in series],
            where="post",
            color="#8aabc7",
            lw=1.0,
            alpha=0.62,
            label="원본 ADC" if FONT else "Raw ADC",
        )
        adc.step(
            ts,
            np.asarray([p.get("median", p["adc"]) for p in series], dtype=float),
            where="post",
            color=BLUE,
            lw=1.35,
            alpha=0.9,
            label="입력 ADC" if FONT else "Input ADC",
        )
        adc.set_yticks([0, 256, 512, 768, ADC_MAX])
        adc.set_ylim(0, ADC_MAX)
        high = max([1, *(v for v in values if v is not None), *(y for _, y in peaks)])
        ax.set_ylim(0, min(MAX_KG, high * 1.12))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        _legend(self.axes, 70)
        self._cursor = ax.axvline(0, color="#506478", lw=1.2, ls=":", visible=False)
        self.bounds = (min(0, ts[0]), max(self.minimum_span, ts[-1]))
        self.show_all()

    def _set_view(self, left, width):
        start, end = self.bounds
        width = min(end - start, max(self.minimum_span, width))
        left = max(start, min(end - width, left))
        self.ax.set_xlim(left, left + width)
        self.range_changed.emit(left, left + width)
        self.draw_idle()

    def pick(self, event):
        if event.xdata is not None:
            self.time_chosen.emit(event.xdata)

    def mark_time(self, time):
        if self._cursor is None:
            return
        self._cursor.set_visible(time is not None)
        if time is not None:
            self._cursor.set_xdata([time, time])
            left, right = self.ax.get_xlim()
            if not left <= time <= right:
                self.zoom(1, time, center=True)
        self.draw_idle()

    def keyPressEvent(self, event):
        if event.modifiers() & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier):
            return super().keyPressEvent(event)
        key = event.key()
        if key in (Qt.Key_Plus, Qt.Key_Equal, Qt.Key_Minus):
            self.zoom(1.6 if key == Qt.Key_Minus else 0.625)
        elif key in (Qt.Key_Left, Qt.Key_Right):
            a, b = self.top.get_xlim()
            self.pan_to(a + (b - a) * (-0.2 if key == Qt.Key_Left else 0.2))
        elif key in (Qt.Key_Home, Qt.Key_0):
            self.show_all()
        else:
            return super().keyPressEvent(event)
        event.accept()
