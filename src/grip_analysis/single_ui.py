"""Read-only, single-session ADC lookup and comparison against a saved model."""

from datetime import datetime
from pathlib import Path

from PySide6 import QtCore as C
from PySide6 import QtGui as G
from PySide6 import QtWidgets as W

from .preview import HISTORY_COUNT, MODEL_NAMES, predict
from .protocol import ADC_MAX
from .series_ui import SeriesDialog
from .single_compare import comparison, compatible_models
from .single_export import export_curve
from .single_fit import MAX_KG, NAMES, bounded_kg, fit_responses, round_adc
from .single_plot import RelationChart
from .single_run import build_curve
from .widgets import button, col, label, panel, row, run_label, spin, tree


def kg(value):
    if value is None:
        return "범위 밖"
    if value >= 1e5 or 0 < value < 0.005:
        return f"{value:.3g} kgf"
    return f"{value:.2f} kgf"


def stamp(iso):
    try:
        return datetime.fromisoformat(iso).astimezone().strftime("%y.%m.%d %H:%M")
    except ValueError:
        return iso[:16]


class SingleRun(W.QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        self.run = self.sync = self.curve = self.snapshot = self.score = None
        self.fits = {}
        self.fit = None
        self.version = ""
        self.samples = ()
        self.source = W.QComboBox()
        self.version_box = W.QComboBox()
        self.compare_box = W.QComboBox()
        self.source.setMinimumContentsLength(20)
        self.compare_box.setMinimumContentsLength(16)
        for combo, title in (
            (self.source, "측정 회차"),
            (self.version_box, "분석 버전"),
            (self.compare_box, "비교 모델"),
        ):
            combo.setAccessibleName(title)
            combo.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Fixed)
        self.version_box.setMinimumContentsLength(11)
        self.compare_box.setToolTip(
            "같은 측정 조건으로 저장된 모델과 비교합니다. 활성 모델은 바뀌지 않습니다."
        )
        self.export_btn = button("보정표 CSV", self.export)
        self.export_btn.setToolTip("승인점, 정수 ADC 조회표와 회귀식 계산 결과를 저장합니다.")
        self.series_btn = button("시계열 보기 · 저장", self.show_series, True)
        self.series_btn.setToolTip(
            "보드 시각별 실측 ADC와 추정 악력을 확인하고 CSV와 계산식 JSON으로 저장합니다."
        )
        self.conditions = label()
        self.conditions.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        self.notice = label()
        self.notice.setStyleSheet("color:#965313;font-weight:600;")
        self.summary = label()
        self.summary.setStyleSheet("color:#39566d;font-weight:600;")
        self.correlation = label("—", "metric")
        self.fit_box = W.QComboBox()
        self.fit_box.setAccessibleName("회귀식 선택")
        self.fit_box.setToolTip(
            "승인점으로 계수를 구합니다. R²와 RMSE는 같은 회차에서 반올림 전 회귀식으로 계산합니다."
        )
        self.plot = RelationChart()
        self.focus = W.QCheckBox("조회 구간 확대")
        self.focus.setToolTip("조회한 kgf 위치를 따라갑니다. 직접 확대하거나 이동하면 해제됩니다.")
        self.focus.toggled.connect(self.plot.focus_query)
        self.adc_zoom = W.QCheckBox("ADC도 확대")
        self.adc_zoom.setToolTip(
            "현재 구간의 ADC에 맞춘 뒤 두 축을 함께 확대하고 드래그합니다. 해제하면 ADC 0~1023으로 돌아갑니다."
        )
        self.adc_zoom.toggled.connect(self.plot.enable_adc_zoom)
        self.plot.navigated.connect(self.stop_following)
        self.plot.restored.connect(self.reset_controls)
        self.direction = W.QComboBox()
        self.direction.addItems(["kgf → ADC", "ADC → kgf"])
        self.direction.setAccessibleName("조회 방향")
        self.force = spin(0, MAX_KG, 2)
        self.force.setAccessibleName("한 회차 조회 kgf")
        self.adc = W.QSpinBox()
        self.adc.setRange(0, ADC_MAX)
        self.adc.setAccessibleName("한 회차 조회 ADC")
        self.input = W.QStackedWidget()
        self.input.setSizePolicy(W.QSizePolicy.Fixed, W.QSizePolicy.Fixed)
        self.input.setFixedWidth(100)
        for widget in (self.force, self.adc):
            widget.setKeyboardTracking(True)
            self.input.addWidget(widget)
        self.estimate = label("—", "metric")
        self.range_label = label()
        self.status = label()
        self.status.setWordWrap(True)
        self.alternatives = label()
        self.alternatives.setWordWrap(True)
        self.alternatives.setStyleSheet("color:#24506a;font-weight:600;")
        self.observed = label()
        self.observed.setWordWrap(True)
        self.previous = label()
        self.previous.setWordWrap(True)
        self.previous.setStyleSheet("font-weight:600;color:#1565ae;")
        self.metrics = label()
        self.metrics.setWordWrap(True)
        self.table = tree(
            ["판독", "승인 kgf", "ADC 중앙값", "추정 ADC", "모델 kgf", "잔차", "사용 여부"]
        )
        self.table.headerItem().setToolTip(
            2,
            "판독 시점 전후 50 ms의 실측 ADC 중앙값입니다. 표본 수가 짝수이면 소수가 될 수 있습니다.",
        )
        self.table.headerItem().setToolTip(
            3, "승인 kgf로 추정한 ADC입니다. 소수점 이하는 0.5부터 올립니다."
        )
        self.table.headerItem().setToolTip(
            4,
            f"시계열 모델은 판독 시점까지 연속 ADC {HISTORY_COUNT}개가 있는 승인점에서만 비교합니다.",
        )
        self.table.headerItem().setToolTip(
            5, "실측 ADC 중앙값에서 반올림한 추정 ADC를 뺀 값입니다."
        )
        self.table.setAccessibleName("승인 최고값과 추정값")
        self.table.setAlternatingRowColors(True)
        self.table.setMinimumHeight(120)
        self.table.header().setSectionResizeMode(W.QHeaderView.ResizeToContents)
        self.table.setSelectionMode(W.QAbstractItemView.SingleSelection)
        self.method = label("", "readout")
        self.method.setStyleSheet("font-weight:600;color:#155366;")
        self.method.setWordWrap(True)
        self.method.setToolTip(
            "round는 0.5부터 올립니다. 역산은 반올림 전 식에 정수 ADC를 대입해 악력을 추정합니다."
        )
        self.comparison = panel(self.previous, self.metrics, padding=12)
        self.error = label("", "readout")
        self.error.setWordWrap(True)
        self.error.setAlignment(C.Qt.AlignCenter)
        self.body = W.QStackedWidget()
        self.body.addWidget(panel(self.error))
        top = row(
            label("측정 회차"),
            self.source,
            label("분석 버전"),
            self.version_box,
            label("비교 모델"),
            self.compare_box,
            self.export_btn,
            self.series_btn,
        )
        for i, stretch in [(1, 4), (3, 3), (5, 5)]:
            top.setStretch(i, stretch)
        graph = panel(
            row(self.fit_box, None, self.correlation),
            row(self.summary, None, self.focus, self.adc_zoom),
            self.plot,
            self.navigation(),
            self.method,
            padding=15,
        )
        graph.layout().setStretch(2, 1)
        query = panel(
            row(self.direction, self.input, None, self.estimate),
            self.status,
            self.range_label,
            self.observed,
            self.alternatives,
            padding=12,
        )
        query.layout().setSpacing(7)
        self.side = W.QWidget()
        self.side.setFixedWidth(426)
        self.side.setLayout(
            col(
                query,
                self.comparison,
                panel(
                    row(label("승인 최고값", "readout"), None, label("행을 누르면 ADC 조회")),
                    self.table,
                    padding=12,
                ),
            )
        )
        self.side.layout().setStretch(2, 1)
        content = W.QWidget()
        content.setLayout(row(graph, self.side))
        self.body.addWidget(content)
        status = row(self.conditions, self.notice)
        status.setStretch(0, 1)
        self.setLayout(col(panel(top, status, padding=12), self.body))
        self.source.currentIndexChanged.connect(self.change_run)
        self.version_box.currentIndexChanged.connect(self.analyze)
        self.compare_box.currentIndexChanged.connect(self.change_model)
        self.fit_box.currentIndexChanged.connect(self.change_fit)
        self.plot.chosen.connect(self.lookup_kg)
        self.direction.currentIndexChanged.connect(self.input.setCurrentIndex)
        self.direction.currentIndexChanged.connect(self.lookup)
        self.force.valueChanged.connect(lambda: self.select_direction(0))
        self.adc.valueChanged.connect(lambda: self.select_direction(1))
        self.table.itemClicked.connect(self.lookup_row)
        self.table.itemActivated.connect(self.lookup_row)

    def navigation(self):
        self.kg_bar = W.QScrollBar(C.Qt.Horizontal)
        self.kg_bar.setObjectName("timeBar")
        self.kg_bar.setAccessibleName("그래프 악력 구간")
        self.kg_bar.setFocusPolicy(C.Qt.StrongFocus)
        self.kg_bar.setToolTip(f"0~{MAX_KG:g} kgf 이동 · 드래그 또는 Shift + 휠")
        self.kg_bar.valueChanged.connect(
            lambda value: self.plot.pan_to(
                MAX_KG if value == self.kg_bar.maximum() else value / 1000
            )
        )
        self.kg_range = label()
        self.kg_range.setAlignment(C.Qt.AlignRight | C.Qt.AlignVCenter)
        self.kg_range.setFixedWidth(120)
        self.earlier = button(
            "‹", lambda: self.kg_bar.triggerAction(W.QAbstractSlider.SliderSingleStepSub)
        )
        self.later = button(
            "›", lambda: self.kg_bar.triggerAction(W.QAbstractSlider.SliderSingleStepAdd)
        )
        self.zoom_out = button("−", lambda: self.plot.zoom(1.6))
        self.zoom_in = button("+", lambda: self.plot.zoom(0.625))
        self.reset_plot = button("전체", self.plot.show_all)
        self.reset_plot.setToolTip("측정점과 조회값이 보이도록 복원 · ADC 0~1023 (Home 또는 0)")
        for control, title in (
            (self.earlier, "왼쪽으로 이동"),
            (self.later, "오른쪽으로 이동"),
            (self.zoom_out, "그래프 축소"),
            (self.zoom_in, "그래프 확대"),
        ):
            control.setFixedWidth(36)
            control.setAutoRepeat(True)
            control.setToolTip(title)
            control.setAccessibleName(title)
        self.plot.range_changed.connect(self.sync_range)
        controls = row(
            self.zoom_out,
            self.zoom_in,
            self.reset_plot,
            self.earlier,
            self.kg_bar,
            self.later,
            self.kg_range,
        )
        controls.setSpacing(6)
        controls.setStretch(4, 1)
        return controls

    def stop_following(self):
        with C.QSignalBlocker(self.focus):
            self.focus.setChecked(False)

    def reset_controls(self):
        self.stop_following()
        with C.QSignalBlocker(self.adc_zoom):
            self.adc_zoom.setChecked(False)

    def sync_range(self, left, right):
        width = round((right - left) * 1000)
        bar = self.kg_bar
        with C.QSignalBlocker(bar):
            bar.setRange(0, round(MAX_KG * 1000) - width)
            bar.setPageStep(width)
            bar.setSingleStep(max(1, width // 5))
            bar.setValue(round(left * 1000))
        bar.setEnabled(bar.maximum() > 0)
        self.earlier.setEnabled(bar.value() > 0)
        self.later.setEnabled(bar.value() < bar.maximum())
        self.zoom_in.setEnabled(width > round(self.plot.minimum_span * 1000))
        self.zoom_out.setEnabled(bar.maximum() > 0)
        self.kg_range.setText(f"{left:.2f} – {right:.2f} kgf")

    def refresh(self, runs):
        current = self.main.run
        with C.QSignalBlocker(self.source):
            self.source.clear()
            for run in runs:
                if not run.complete:
                    continue
                self.source.addItem(f"{run_label(run)}   ·   {stamp(run.created)}", run.run_id)
                self.source.setItemData(
                    self.source.count() - 1, f"{run.run_id}\n{run.name}".strip(), C.Qt.ToolTipRole
                )
            if current and (index := self.source.findData(current.run_id)) >= 0:
                self.source.setCurrentIndex(index)
        self.change_run()

    def change_run(self):
        m = self.main
        rid = self.source.currentData()
        opened = m.run and rid == m.run.run_id
        self.run = m.store.run(rid) if rid else None
        with C.QSignalBlocker(self.version_box):
            self.version_box.clear()
            if rid:
                if opened and m.dirty:
                    self.version_box.addItem("현재 편집본 · 저장 전", "draft")
                for rev in reversed(m.store.revisions(rid)):
                    self.version_box.addItem(rev, rev)
                if opened and not m.dirty and m.revision:
                    self.version_box.setCurrentIndex(self.version_box.findData(m.revision))
        self.models = {s["model_id"]: s for s in compatible_models(m.store, self.run)}
        with C.QSignalBlocker(self.compare_box):
            self.compare_box.clear()
            self.compare_box.addItem("비교 안 함" if self.models else "같은 조건의 모델 없음")
            active = m.store.active()["model_id"]
            for mid, snap in self.models.items():
                name = MODEL_NAMES[snap["model"]["kind"]]
                suffix = (
                    " · 측정 당시"
                    if mid == self.run.model_id
                    else " · 활성"
                    if mid == active
                    else ""
                )
                self.compare_box.addItem(f"{mid[:8]} · {name}{suffix}", mid)
                self.compare_box.setItemData(
                    self.compare_box.count() - 1, stamp(snap["created"]), C.Qt.ToolTipRole
                )
            if self.run and self.run.model_id in self.models:
                self.compare_box.setCurrentIndex(self.compare_box.findData(self.run.model_id))
        self.analyze()

    def analyze(self):
        m = self.main
        run = self.run
        self.version = self.version_box.currentData()
        self.curve = self.snapshot = self.sync = self.score = None
        self.fit = None
        self.fits = {}
        self.body.setCurrentIndex(0)
        self.notice.clear()
        self.conditions.clear()
        self.table.clear()
        self.export_btn.setEnabled(False)
        self.samples = ()
        self.series_btn.setEnabled(False)
        self.compare_box.setEnabled(False)
        if not run:
            self.error.setText("ADC 측정 회차를 열고 03 신호 검토에서 최고값을 승인하세요.")
            return
        c = run.conditions
        if c:
            self.conditions.setText(
                f"{c.sensor}   /   {c.resistance}   /   {c.voltage}   /   {c.mount}"
            )
            self.conditions.setToolTip(self.conditions.text())
        if not self.version:
            self.error.setText("저장된 분석이 없습니다. 02 영상 정렬에서 영상을 연결하세요.")
            return
        try:
            if self.version == "draft":
                data, samples = m.analysis, m.samples
            else:
                data = m.store.load(run.run_id, self.version)
                samples = m.store.samples(run.run_id)
            self.sync = data.sync
            self.curve = build_curve(run, samples, data)
            self.fits = fit_responses(self.curve)
        except (OSError, ValueError, KeyError) as exc:
            self.curve = None
            self.error.setText(f"한 회차 분석을 준비하지 못했습니다.\n{exc}")
            return
        curve = self.curve
        warnings = []
        if run.synthetic:
            warnings.append("합성 데모")
        if run.status == "review":
            warnings.append("보드 지연 검토 필요")
        if self.sync.lag_ms is None:
            warnings.append("표시 지연 미확정 · 0 ms 가정")
        if not self.sync.confirmed:
            warnings.append("품질 검토 전")
        self.notice.setText(
            "참고용   /   " + "   /   ".join(warnings)
            if warnings
            else "한 회차 추정 · 모델 적용 안 함"
        )
        self.notice.setToolTip(run.reason if run.status == "review" else self.notice.text())
        with C.QSignalBlocker(self.fit_box):
            selected = self.fit_box.currentData()
            self.fit_box.clear()
            for kind, fit in self.fits.items():
                self.fit_box.addItem(f"{NAMES[kind]}  ·  RMSE {fit.rmse:.2f} ADC", kind)
            self.fit_box.setCurrentIndex(max(0, self.fit_box.findData(selected)))
        self.fit = self.fits[self.fit_box.currentData()]
        self.range_label.setText(
            f"실측 범위    {self.fit.low_kg:.2f}–{self.fit.high_kg:.2f} kgf     ·     ADC {self.fit.low_adc:g}–{self.fit.high_adc:g}"
        )
        for point in curve.points:
            item = W.QTreeWidgetItem(
                [
                    point.reading_id,
                    f"{point.kg:.2f}",
                    f"{point.adc:g}",
                    "",
                    "",
                    "",
                    point.reason or "사용",
                ]
            )
            item.setData(0, C.Qt.UserRole, point.adc)
            if point.reason:
                for col_index in range(self.table.columnCount()):
                    item.setForeground(col_index, G.QBrush(G.QColor("#91601e")))
                    item.setToolTip(col_index, f"추정선 계산에서 제외 · {point.reason}")
            self.table.addTopLevelItem(item)
        self.export_btn.setEnabled(True)
        self.samples = tuple(samples)
        self.series_btn.setEnabled(True)
        self.compare_box.setEnabled(bool(self.models))
        self.body.setCurrentIndex(1)
        with C.QSignalBlocker(self.force), C.QSignalBlocker(self.adc):
            self.force.setValue((self.fit.low_kg + self.fit.high_kg) / 2)
            self.adc.setValue(round_adc(curve.x[len(curve.x) // 2]))
        self.describe_fit()
        self.change_model()

    def change_fit(self):
        if not self.curve:
            return
        self.fit = self.fits[self.fit_box.currentData()]
        self.describe_fit()
        self.redraw()

    def describe_fit(self):
        curve, fit = self.curve, self.fit
        mae, count = fit.inverse_error(curve)
        coverage = f"  ({count}/{len(curve.used)})" if count < len(curve.used) else ""
        error = kg(mae) if mae is not None else "—"
        self.correlation.setText(f"R²  {fit.r2:.3f}    ·    역산 MAE  {error}{coverage}")
        self.correlation.setToolTip(
            f"ADC 회귀식의 결정계수 R²와 원본의 피어슨 r({curve.r:.3f})은 서로 다릅니다.\n"
            f"역산 MAE는 역산 가능한 승인점 {count}/{len(curve.used)}개의 kgf 평균 절대오차입니다.\n"
            "같은 회차의 적합 결과입니다. 새 회차의 예측 정확도는 별도 검증이 필요합니다."
        )
        note = {
            "log": "0 kgf에서 ADC 0 가정",
            "saturation": f"포화 한계 ADC {fit.a + fit.b:.2f}",
            "linear": "두 점으로 계산한 직선" if len(curve.used) == 2 else "기울기 일정",
        }[fit.kind]
        self.summary.setText(
            f"승인 최고값 {len(curve.points)}개 중 {len(curve.used)}개 사용    ·    {note}"
        )
        self.method.setText(f"{fit.formula}\n{fit.inverse_formula}")
        for i, point in enumerate(curve.points):
            item = self.table.topLevelItem(i)
            value = fit.adc(point.kg) if not point.reason else None
            item.setText(3, str(value) if value is not None else "—")
            item.setText(5, f"{point.adc - value:+g}" if value is not None else "—")

    def change_model(self):
        if not self.curve:
            return
        self.snapshot = self.models.get(self.compare_box.currentData())
        self.score = None
        self.comparison.setVisible(bool(self.snapshot))
        self.table.setColumnHidden(4, self.snapshot is None)
        if self.snapshot:
            score = self.score = comparison(
                self.main.store, self.run, self.curve, self.snapshot, samples=self.samples
            )
            for index, point in enumerate(self.curve.points):
                item = self.table.topLevelItem(index)
                estimate = bounded_kg(score.predictions[index])
                item.setText(4, f"{estimate:.2f}" if estimate is not None else "—")
                if not point.reason:
                    item.setToolTip(4, self.unavailable() if estimate is None else "")
            stats = (
                f"평균 절대오차 {score.mae:.2f} kgf   ·   최대 {score.max_error:.2f} kgf"
                if score.count
                else self.unavailable()
            )
            self.metrics.setText(
                f"{score.provenance}    ·    승인점 {score.count}/{score.total}개 비교\n{stats}"
            )
            self.metrics.setToolTip(
                "선택한 모델의 예상값을 이 회차의 실제 승인값과 대조한 결과입니다."
            )
        self.redraw()

    def redraw(self):
        self.plot.draw_curve(
            self.curve,
            self.fit,
            self.snapshot["model"] if self.snapshot else None,
            self.score.predictions if self.score else (),
        )
        self.lookup(redrawing=True)

    @property
    def uses_history(self):
        return self.snapshot is not None and self.snapshot["model"]["kind"] == "torch_history"

    def unavailable(self):
        if self.uses_history:
            return f"범위 밖이거나 연속 ADC {HISTORY_COUNT}개가 부족합니다."
        return "모델 범위 밖입니다."

    def lookup_row(self, item, column):
        self.lookup_adc(item.data(0, C.Qt.UserRole))
        if not self.uses_history:
            return
        index = self.table.indexOfTopLevelItem(item)
        point = self.curve.points[index]
        other = bounded_kg(self.score.predictions[index])
        if other is None:
            self.previous.setText(point.reason or self.unavailable())
            return
        self.previous.setText(
            f"{point.reading_id} · 시계열 추정 {kg(other)}   ·   승인값 대비 {other - point.kg:+.2f} kgf"
        )
        self.plot.show_query(
            point.adc, bounded_kg(self.fit.kg(point.adc)), other, self.focus.isChecked()
        )

    def lookup_adc(self, adc):
        with C.QSignalBlocker(self.adc):
            self.adc.setValue(round_adc(adc))
        self.select_direction(1)

    def lookup_kg(self, force):
        with C.QSignalBlocker(self.force):
            self.force.setValue(force)
        self.select_direction(0)

    def select_direction(self, index):
        if self.direction.currentIndex() == index:
            self.lookup()
        else:
            self.direction.setCurrentIndex(index)

    def lookup(self, *, redrawing=False):
        fit, curve = self.fit, self.curve
        if not fit:
            return
        forward = self.direction.currentIndex() == 0
        if forward:
            estimate = self.force.value()
            adc = fit.adc(estimate)
            status = fit.status(estimate, adc)
            result = f"ADC {adc}" if adc is not None else "ADC 범위 밖"
            if adc is not None:
                with C.QSignalBlocker(self.adc):
                    self.adc.setValue(adc)
            observed = [p.adc for p in curve.used if p.kg == estimate]
            detail = f"실측 ADC 중앙값   {observed[0]:g}" if observed else "해당 kgf의 승인점 없음"
        else:
            adc = self.adc.value()
            raw = fit.kg(adc)
            status = fit.status(raw, adc)
            estimate = bounded_kg(raw)
            result = kg(estimate) if estimate is not None else "역산 불가"
            if status == "outside_display":
                result = f"{MAX_KG:g} kgf 초과"
            if estimate is not None:
                with C.QSignalBlocker(self.force):
                    self.force.setValue(estimate)
            observed = [p.kg for p in curve.used if p.adc == adc]
            if observed:
                span = (
                    f"{min(observed):.2f}–{max(observed):.2f}"
                    if len(observed) > 1
                    else f"{observed[0]:.2f}"
                )
                detail = f"이 ADC의 승인값   {span} kgf   ·   {len(observed)}개"
            else:
                detail = "해당 ADC의 승인점 없음"
        self.estimate.setText(result)
        reason = (
            "계산값이 ADC 0~1023을 벗어납니다."
            if forward
            else "이 식으로 계산할 수 있는 0 kgf 이상의 값이 없습니다."
        )
        if not forward and fit.kind == "saturation" and adc >= fit.a + fit.b:
            reason = f"포화 한계 ADC {fit.a + fit.b:.2f} 이상은 역산할 수 없습니다."
        self.status.setText(
            {
                "in_range": "측정 범위 안 · 회귀식 추정",
                "extrapolated": "외삽 · kgf 또는 ADC가 실측 범위 밖입니다.",
                "outside_display": f"조회 범위는 0~{MAX_KG:g} kgf입니다.",
                "undefined": reason,
            }[status]
        )
        color = "#00776a" if status == "in_range" else "#965313"
        self.status.setStyleSheet(f"color:{color};font-weight:600;")
        self.estimate.setStyleSheet(f"color:{color};")
        self.observed.setText(detail)
        alternatives = []
        for kind, candidate in self.fits.items():
            if candidate is fit:
                continue
            if forward:
                value = candidate.adc(estimate)
                text = f"ADC {value}" if value is not None else "범위 밖"
                state = candidate.status(estimate, value)
            else:
                value = candidate.kg(adc)
                text = kg(value) if value is not None else "역산 불가"
                state = candidate.status(value, adc)
            if state == "outside_display":
                text = f"{MAX_KG:g} kgf 초과"
            elif state == "extrapolated":
                text += " (외삽)"
            alternatives.append(f"{NAMES[kind]}  {text}")
        self.alternatives.setText("    ·    ".join(alternatives))
        self.alternatives.setVisible(bool(alternatives))
        other = None
        if self.uses_history:
            self.previous.setText("시계열 추정은 아래 표에서 판독 행을 선택하세요.")
        elif self.snapshot:
            other = bounded_kg(predict(self.snapshot["model"], adc))
            diff = (
                f"   ·   한 회차 − 모델  {estimate - other:+.2f} kgf"
                if other is not None and estimate is not None
                else ""
            )
            self.previous.setText(f"비교 모델  {kg(other)}{diff}")
        self.plot.show_query(adc, estimate, other, self.focus.isChecked(), redrawing=redrawing)

    def show_series(self):
        if self.fit and self.samples:
            SeriesDialog(self).open()

    def export(self):
        if not self.curve:
            return
        name = f"adc-kg-{self.run.run_id[:8]}-{self.version}.csv"
        path, _ = W.QFileDialog.getSaveFileName(self, "한 회차 분석 저장", name, "CSV (*.csv)")
        if path:
            try:
                export_curve(
                    Path(path),
                    self.run,
                    self.version,
                    self.sync,
                    self.curve,
                    self.snapshot,
                    self.fit,
                    samples=self.samples,
                )
                self.main.message(f"한 회차 결과 저장 완료 · {path}")
            except OSError as exc:
                self.main.message(f"새 파일명을 선택하세요 · {exc}")
