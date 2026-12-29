"""Read-only preview and export of a selected single-run response over time."""

from collections import Counter
from pathlib import Path

from PySide6 import QtCore as C
from PySide6 import QtWidgets as W

from .series_chart import SeriesChart
from .single_fit import NAMES
from .single_series import STATUS, estimate_series, export_series
from .widgets import button, col, label, panel, row, run_label


class SeriesDialog(W.QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(C.Qt.WA_DeleteOnClose)
        self.setWindowTitle("한 회차 분석 · ADC와 추정 악력")
        self.resize(940, 710)
        self.run, self.version, self.sync = parent.run, parent.version, parent.sync
        self.curve, self.fit = parent.curve, parent.fit
        self.points = estimate_series(parent.samples, self.fit)
        counts = Counter(p.status for p in self.points)
        title = label(f"시계열  ·  {NAMES[self.fit.kind]}", "heading")
        source = label(f"{run_label(self.run)}   /   {self.version}   ·   {parent.notice.text()}")
        source.setWordWrap(True)
        stats = label(
            f"전체 {len(self.points)}개    ·    "
            + "    ·    ".join(
                f"{text} {counts[code]}개" for code, text in STATUS.items() if counts[code]
            ),
            "readout",
        )
        self.chart = SeriesChart(self.points, self.curve, self.run.led_us / 1e6)
        self.chart.selected.connect(self.inspect)
        self.readout = label(
            "그래프에 마우스를 올리면 해당 시점의 표본을 볼 수 있습니다.", "readout"
        )
        self.readout.setStyleSheet("color:#155366;font-weight:600;")
        self.bar = W.QScrollBar(C.Qt.Horizontal)
        self.bar.setObjectName("timeBar")
        self.bar.setAccessibleName("시계열 시간 구간")
        self.bar.valueChanged.connect(lambda v: self.chart.pan_to(v / 1000))
        self.chart.range_changed.connect(self.sync_range)
        self.zoom_in = button("+", lambda: self.chart.zoom(0.625))
        self.zoom_out = button("−", lambda: self.chart.zoom(1.6))
        self.zoom_in.setAccessibleName("시간축 확대")
        self.zoom_out.setAccessibleName("시간축 축소")
        self.sync_range(*self.chart.bounds)
        controls = row(
            self.zoom_out,
            self.zoom_in,
            button("전체", self.chart.show_all),
            self.bar,
            label("휠로 확대 · 드래그로 이동"),
        )
        controls.setStretch(3, 1)
        graph = panel(row(stats, None), self.chart, controls, self.readout, padding=14)
        graph.layout().setStretch(1, 1)
        self.feedback = label(
            "전체 표본은 CSV에, 계산식과 승인 최고값은 같은 이름의 JSON에 저장합니다."
        )
        self.feedback.setWordWrap(True)
        self.feedback.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        self.save_btn = button("CSV + JSON 저장", self.save, True)
        footer = row(self.feedback, button("닫기", self.close), self.save_btn)
        footer.setStretch(0, 1)
        box = col(
            row(title, None, source),
            label(
                "각 시점의 실측 ADC로 악력을 추정합니다. LCD는 최고값을 유지하므로 힘을 풀 때 두 값이 다를 수 있습니다."
            ),
            graph,
            panel(
                label(self.fit.formula, "readout"),
                label(self.fit.inverse_formula, "readout"),
                padding=12,
            ),
            footer,
        )
        box.setContentsMargins(16, 14, 16, 14)
        box.setStretch(2, 1)
        self.setLayout(box)

    def inspect(self, position):
        p = self.points[position]
        value = "—" if p.estimated_kgf is None else f"{p.estimated_kgf:.3f} kgf"
        self.readout.setText(
            f"#{p.index}    ·    {p.elapsed_us / 1e6:.6f}초    ·    ADC {p.adc}"
            f"    ·    추정 {value}    ·    {STATUS[p.status]}"
        )

    def sync_range(self, left, right):
        width = round((right - left) * 1000)
        with C.QSignalBlocker(self.bar):
            self.bar.setRange(0, round(self.chart.bounds[1] * 1000) - width)
            self.bar.setPageStep(width)
            self.bar.setSingleStep(max(1, width // 5))
            self.bar.setValue(round(left * 1000))
        self.bar.setEnabled(self.bar.maximum() > 0)
        self.zoom_out.setEnabled(self.bar.isEnabled())
        self.zoom_in.setEnabled(width > round(self.chart.minimum_span * 1000))

    def save(self):
        name = f"series-{self.run.run_id[:8]}-{self.version}-{self.fit.kind}.csv"
        path, _ = W.QFileDialog.getSaveFileName(
            self, "전체 시계열 CSV와 계산식 JSON 저장", name, "CSV (*.csv)"
        )
        if not path:
            return
        try:
            csv_path, details = export_series(
                Path(path), self.run, self.version, self.sync, self.curve, self.fit, self.points
            )
        except FileExistsError:
            self.feedback.setText("같은 이름의 CSV 또는 JSON이 있습니다. 새 파일명을 선택하세요.")
        except (OSError, ValueError) as exc:
            self.feedback.setText(f"저장할 수 없습니다. {exc}")
        else:
            self.feedback.setText(
                f"{len(self.points)}개 저장 완료 · {csv_path.name} / {details.name}"
            )
            self.feedback.setToolTip(str(csv_path.parent))
