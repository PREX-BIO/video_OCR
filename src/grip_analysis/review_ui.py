from pathlib import Path

from PySide6 import QtCore as C
from PySide6 import QtGui as G
from PySide6 import QtWidgets as W

from .alignment import match
from .auto_review import auto_review, review_queue
from .batch_review import BatchReviewDialog, batch_candidates
from .demo import DemoMovie, display
from .domain import Pair
from .intervals import interval_points
from .ocr_ui import record_for, show_details, show_status
from .plots import Charts
from .preview import previews
from .protocol import DURATION_S
from .review_grid import ReadingGrid, badge
from .review_status import statuses
from .storage import write_csv
from .video import review_crops, thumbnails
from .widgets import button, col, label, panel, pixmap, row, spin, tree


def fmt(n, places=3):
    return "—" if n is None else f"{n:.{places}f}"


class Review(W.QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        self.pairs = []
        self.chart = Charts()
        self.chart.picked.connect(self.select)
        self.title = label("신호 검토", "heading")
        self.subtitle = label()
        self.save_state = label()
        self.states = []
        self.overview = ReadingGrid()
        self.overview.picked.connect(self.pick_reading)
        self.state = label()
        self.position = label()
        self.previous = button("‹ 이전", lambda: self.step(-1))
        self.next = button("다음 ›", lambda: self.step(1))
        self.previous_pending = button("↑ 이전 미확인", lambda: self.jump_pending(-1))
        self.next_pending = button("↓ 다음 미확인", lambda: self.jump_pending(1))
        self.previous.setToolTip("이전 판독값  ←")
        self.next.setToolTip("다음 판독값  →")
        self.picker = W.QComboBox()
        self.picker.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.picker.setMinimumContentsLength(16)
        self.picker.currentIndexChanged.connect(lambda _: self.select(self.current_index()))
        self.pending = {}
        self.auto_count = 0
        self.only_pending = W.QCheckBox("확인 필요만")
        self.only_pending.setToolTip(
            "이동 목록을 확인이 필요한 판독으로 좁힙니다. 승인하거나 제외하면 다음 항목으로 이동합니다."
        )
        self.only_pending.clicked.connect(lambda: self.refresh(self.current_index(), True))
        self.auto_button = button("자동 승인", self.approve_clear)
        self.auto_button.setToolTip(
            "저장된 프레임에서 근거가 충분한 미검토 판독을 자동 승인합니다."
        )
        self.lcd = label("판독을 선택하세요", "display")
        self.lcd.setAlignment(C.Qt.AlignCenter)
        self.lcd.setFixedHeight(96)
        self.photo_label = label()
        self.photo_label.setToolTip(
            "대표 사진은 미리보기에만 적용됩니다. 가운데 사진을 누르면 원래 사진으로 돌아갑니다."
        )
        self.photos = {}
        self.frames = [W.QToolButton() for _ in range(5)]
        for offset, f in enumerate(self.frames, start=-2):
            f.setFixedSize(63, 53)
            f.setIconSize(C.QSize(57, 29))
            f.setToolButtonStyle(C.Qt.ToolButtonTextUnderIcon)
            f.setCursor(C.Qt.PointingHandCursor)
            f.setCheckable(True)
            f.setStyleSheet(
                "QToolButton {border:2px solid transparent;border-radius:5px;font-size:11px;color:#455c6f;}"
                "QToolButton:hover:enabled {background:#e0efee;}"
                "QToolButton:checked {border-color:#00776a;background:#e2f6ef;color:#006658;font-weight:700;}"
            )
            f.clicked.connect(lambda _, n=offset: self.choose_photo(n))
        self.info = label(name="readout")
        self.result = label("—", "metric")
        self.value = spin(0, 99.99, 2, " kg")
        self.value.setAccessibleName("수정할 악력계 값")
        self.value.setKeyboardTracking(True)
        self.value.valueChanged.connect(self.update_actions)
        self.proof = W.QPushButton("판독 근거")
        self.proof.clicked.connect(self.evidence)
        self.ocr_status = label()
        self.advanced = button("고급 분석", self.ocr_details)
        self.approve = button("승인", lambda: self.change("approve"), True)
        self.fix = button("수정 승인", lambda: self.change("correct"))
        self.exclude = button("제외", lambda: self.change("exclude"))
        self.restore = button("제외 취소", lambda: self.change("restore"))
        self.restore.setToolTip("제외하기 직전의 승인 상태와 수정값을 되살립니다.")
        self.unapprove = button("승인 취소", lambda: self.change("unapprove"))
        self.unapprove.setToolTip("수정한 kg 값과 사진은 유지하고 확인 필요 목록으로 돌립니다.")
        self.exclude.setToolTip(
            "이 판독을 검토와 매칭에서 제외합니다. 제외 취소로 되돌릴 수 있습니다."
        )
        self.fix.setToolTip("왼쪽 입력값으로 수정하고 승인합니다. 원본 판독값은 보존됩니다.")
        self.batch = button("일괄 승인", self.open_batch)
        self.batch.setToolTip("이번 회차의 미승인 판독을 한 번에 선택합니다.")
        self.batch_undo = button("일괄 승인 취소", self.undo_batch)
        self.clear_batch_undo()
        self.confirm = W.QCheckBox("정렬과 품질 검토 완료")
        self.confirm.clicked.connect(self.checked)
        self.save = button("새 버전 저장", main.save, True)
        self.export_btn = button("CSV 내보내기", self.export)
        self.reason = label()
        self.reason.setWordWrap(True)
        self.reason.setMaximumHeight(54)
        self.reason.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        self.info.setStyleSheet("font-size:13px;color:#39566d;")
        self.ocr_status.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Preferred)
        self.ocr_status.setMinimumWidth(0)
        reading_picker = row(self.previous, self.picker, self.next)
        reading_picker.setStretch(1, 1)
        self.detail = panel(
            row(self.state, self.position, None, label("← → 판독 이동")),
            reading_picker,
            row(self.only_pending, None, self.previous_pending, self.next_pending),
            self.lcd,
            row(*self.frames),
            self.photo_label,
            row(self.result, None, self.proof),
            self.reason,
            row(self.ocr_status, self.advanced),
            self.info,
            None,
            row(self.value, self.fix),
            row(self.exclude, self.restore, self.unapprove, self.approve),
            self.confirm,
            padding=13,
        )
        self.detail.setFixedWidth(390)
        self.detail.layout().setSpacing(6)
        self.signals = W.QStackedWidget()
        self.table = tree(["프레임", "영상 시각", "원본 kg", "승인 kg", "검토"])
        self.table.currentItemChanged.connect(self.table_selected)
        self.locate = button("원본 프레임", self.locate_frame)
        self.signals.addWidget(self.chart)
        self.signals.addWidget(self.table)
        self.graph_title = label("시간별 센서값과 악력계 표시값", "metric")
        self.peak_view = W.QPushButton("●  승인 최고값만")
        self.interval_view = W.QPushButton("●  최고값 + ○ 구간")
        self.views = W.QButtonGroup(self)
        for control, color, bg in (
            (self.peak_view, "#a8440a", "#fff2e8"),
            (self.interval_view, "#006890", "#e7f6fc"),
        ):
            control.setCheckable(True)
            control.setStyleSheet(
                "QPushButton {padding:7px 10px;}"
                f"QPushButton:checked {{color:{color};border-color:{color};background:{bg};}}"
            )
            self.views.addButton(control)
        self.peak_view.setChecked(True)
        self.interval_view.setToolTip(
            "주황색은 기존 승인 최고값입니다. 파란색은 LCD 표시가 유지된 구간을 확인하는 용도로만 사용합니다."
        )
        self.interval_step = W.QComboBox()
        self.interval_step.setAccessibleName("구간 표시 간격")
        for ms in (50, 100, 200, 500):
            self.interval_step.addItem(f"{ms / 1000:.2f}초", ms)
        self.interval_step.setCurrentIndex(1)
        self.interval_info = label()
        self.interval_info.setTextFormat(C.Qt.RichText)
        self.interval_info.setStyleSheet("color:#006890;font-weight:600;")
        self.interval_info.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        for w in (self.peak_view, self.interval_view, self.interval_step, self.interval_info):
            w.hide()
        self.interval_view.toggled.connect(self.update_intervals)
        self.interval_step.currentIndexChanged.connect(self.update_intervals)
        self.chart.interval_changed.connect(self.describe_interval)
        self.zoom_buttons = [
            button("−", lambda: self.chart.zoom(1.6)),
            button("+", lambda: self.chart.zoom(0.625)),
            button("전체", self.chart.show_all),
        ]
        self.time_bar = W.QScrollBar(C.Qt.Horizontal)
        self.time_bar.setObjectName("timeBar")
        self.time_bar.setAccessibleName("그래프 시간 구간")
        self.time_bar.setFocusPolicy(C.Qt.StrongFocus)
        self.time_bar.setToolTip("그래프에서 좌우 드래그, 가로 스크롤 또는 Shift + 휠로 이동")
        self.time_bar.valueChanged.connect(self.pan)
        self.earlier = button(
            "‹", lambda: self.time_bar.triggerAction(W.QAbstractSlider.SliderSingleStepSub)
        )
        self.later = button(
            "›", lambda: self.time_bar.triggerAction(W.QAbstractSlider.SliderSingleStepAdd)
        )
        for arrow, name in [(self.earlier, "이전 시간 구간"), (self.later, "다음 시간 구간")]:
            arrow.setFixedWidth(38)
            arrow.setAutoRepeat(True)
            arrow.setAccessibleName(name)
            arrow.setToolTip(name)
        self.time_label = label()
        self.time_label.setFixedWidth(118)
        self.time_label.setAlignment(C.Qt.AlignRight | C.Qt.AlignVCenter)
        self.timeline = W.QWidget()
        self.timeline.setLayout(row(self.earlier, self.time_bar, self.later, self.time_label))
        self.timeline.layout().setStretch(1, 1)
        self.chart.range_changed.connect(self.sync_range)
        box = col(
            row(
                self.title,
                self.save_state,
                None,
                self.auto_button,
                self.batch_undo,
                self.batch,
                self.export_btn,
                self.save,
            ),
            self.subtitle,
            row(
                panel(
                    row(
                        self.graph_title,
                        self.peak_view,
                        self.interval_view,
                        self.interval_step,
                        None,
                        self.locate,
                        *self.zoom_buttons,
                    ),
                    self.interval_info,
                    self.signals,
                    self.timeline,
                    self.overview,
                    padding=13,
                ),
                self.detail,
            ),
        )
        self.setLayout(box)
        for widget in (
            self.main,
            self,
            self.chart,
            self.picker,
            *main.nav,
            *self.findChildren(W.QAbstractButton),
        ):
            widget.installEventFilter(self)

    def eventFilter(self, target, event):
        if (
            event.type() == C.QEvent.KeyPress
            and self.isVisible()
            and self.isEnabled()
            and event.modifiers() in (C.Qt.NoModifier, C.Qt.ShiftModifier)
            and not W.QApplication.activePopupWidget()
            and not isinstance(
                W.QApplication.focusWidget(),
                (W.QAbstractSpinBox, W.QLineEdit, W.QAbstractSlider, W.QAbstractItemView),
            )
        ):
            if event.key() in (C.Qt.Key_Left, C.Qt.Key_Right):
                delta = 1 if event.key() == C.Qt.Key_Right else -1
                if event.modifiers() == C.Qt.ShiftModifier:
                    if self.photos:
                        self.choose_photo(
                            self.photo_frame() - self.pairs[self.current_index()].frame + delta
                        )
                else:
                    self.step(delta)
                return True
            if event.modifiers() == C.Qt.NoModifier and event.key() in (C.Qt.Key_Up, C.Qt.Key_Down):
                self.jump_pending(1 if event.key() == C.Qt.Key_Down else -1)
                return True
        return super().eventFilter(target, event)

    def jump_pending(self, direction):
        indices = [i for i, state in enumerate(self.states) if state == "확인 필요"]
        if indices:
            current = self.current_index()
            ordered = indices[::direction]
            self.select(next((i for i in ordered if (i - current) * direction > 0), ordered[0]))

    def pick_reading(self, index):
        self.setFocus()
        self.select(index)

    def show_saved_state(self):
        if self.main.dirty:
            self.save_state.setText("저장 전")
            self.save_state.setStyleSheet("color:#955000;font-weight:700;")
        else:
            version = self.main.revision
            self.save_state.setText(f"{version} 저장됨" if version else "")
            self.save_state.setStyleSheet("color:#00776a;")

    def update_intervals(self):
        m = self.main
        available = bool(m.samples and self.pairs and m.analysis.sync.aligned(m.run))
        self.graph_title.setVisible(not available)
        self.peak_view.setVisible(available)
        self.interval_view.setVisible(available)
        active = available and self.interval_view.isChecked()
        self.interval_step.setVisible(active)
        self.interval_info.setVisible(active)
        points = (
            interval_points(
                m.run, m.samples, m.analysis, self.pairs, self.interval_step.currentData()
            )
            if active
            else []
        )
        self.chart.set_intervals(points)
        self.describe_interval(None)

    def describe_interval(self, point):
        if point:
            text = (
                f"○ {point.start:.3f}–{point.end:.3f}초　·　LCD {point.kg:.2f} kg"
                f"　·　ADC {point.low}–{point.high} (중앙 {point.adc:g})"
                f"　·　표시 유지 중 ADC {point.hold_low}–{point.hold_high}"
            )
            tip = (
                f"{point.reading_id}   ·   LCD 유지 {point.hold_start:.3f}–{point.hold_end:.3f}초\n"
                "구간을 클릭해 표시를 고정하거나 다시 클릭해 해제하세요. 오른쪽 편집 대상은 그대로 유지됩니다."
            )
        else:
            text = (
                '<span style="color:#ad470e">● 승인 최고값</span>　 ○ 구간 참고용　'
                '<span style="font-weight:400;color:#39566d">파란 점에 마우스를 올리면 ADC 범위가 보입니다. 클릭하면 고정됩니다.</span>'
                if self.chart.intervals
                else "구간을 표시할 연속 판독이 없습니다. 승인 상태와 영상 분석 기록을 확인하세요."
            )
            tip = (
                "구간 중앙에 승인된 LCD 표시가 이어지는 곳만 표시합니다.\n"
                "유지된 최대값은 순간 힘과 다를 수 있습니다. 구간 점은 승인, CSV, 보정 및 학습에서 제외됩니다."
            )
        self.interval_info.setText(text)
        self.interval_info.setToolTip(tip)

    def sync_range(self, left, right):
        start, end = self.chart.bounds
        width = round((right - left) * 1000)
        with C.QSignalBlocker(self.time_bar):
            self.time_bar.setRange(0, round((end - start) * 1000) - width)
            self.time_bar.setPageStep(width)
            self.time_bar.setSingleStep(max(1, width // 5))
            self.time_bar.setValue(round((left - start) * 1000))
        self.time_bar.setEnabled(self.time_bar.maximum() > 0)
        self.earlier.setEnabled(self.time_bar.value() > 0)
        self.later.setEnabled(self.time_bar.value() < self.time_bar.maximum())
        self.time_label.setText(f"{left:.2f} – {right:.2f}초")

    def pan(self, milliseconds):
        start, end = self.chart.bounds
        self.chart.pan_to(
            end if milliseconds == self.time_bar.maximum() else start + milliseconds / 1000
        )

    def locate_frame(self):
        index = self.current_index()
        self.main.goto(1)
        if index >= 0:
            self.main.video.slider.setValue(self.pairs[index].frame)

    def table_selected(self, item):
        if item:
            self.select(self.table.indexOfTopLevelItem(item))

    def current_index(self):
        index = self.picker.currentData()
        return index if index is not None else -1

    def step(self, step):
        row_index = self.picker.currentIndex() + step
        if 0 <= row_index < self.picker.count():
            self.picker.setCurrentIndex(row_index)

    def approve_clear(self):
        m = self.main
        if m.video.needs_analysis() or not self.pairs:
            return
        before = len(m.analysis.edits)
        auto_review(m.run, m.samples, m.analysis)
        added = len(m.analysis.edits) - before
        if added:
            self.clear_batch_undo()
            m.dirty = True
        self.only_pending.setChecked(True)
        self.refresh(0, True)
        m.message(
            f"자동 승인 {added}개 · 확인 필요 {len(self.pending)}개"
            + (" · 새 버전 저장을 눌러 반영하세요." if added else "")
        )

    def refresh(self, index=0, keep_limits=False):
        m = self.main
        run, a = m.run, m.analysis
        self.pairs = match(run, m.samples, a) if run else []
        self.pending = review_queue(run, m.samples, a)
        self.states = statuses(run, a, self.pairs, self.pending)
        for p, state in zip(self.pairs, self.states, strict=True):
            if state == "확인 필요":
                self.pending.setdefault(
                    p.reading_id, p.reason.replace(" / 동기화 없음", "") or "승인 대기"
                )
        self.auto_count = self.states.count("자동 승인")
        self.overview.populate(self.pairs, self.states, self.pending)
        self.show_saved_state()
        aligned = bool(
            run and run.complete and m.samples and a.sync.aligned(run) and not run.synthetic
        )
        self.previous_pending.setEnabled(bool(self.pending))
        self.next_pending.setEnabled(bool(self.pending))
        self.only_pending.setText(f"확인 필요만 ({len(self.pending)})")
        self.only_pending.setEnabled(bool(self.pending))
        self.auto_button.setVisible(bool(aligned and self.pending and a.frames and not a.sync.clip))
        if index < 0:
            self.only_pending.setChecked(bool(a.sync.clip or self.auto_count))
        if not self.pending:
            self.only_pending.setChecked(False)
        self.predictions = (
            previews(m.store, run, self.pairs, None if m.dirty else m.revision) if run else []
        )
        self.title.setText(
            "신호 검토" if m.samples else "영상 단독 검토" if run else "회차를 열어 주세요"
        )
        approved = sum(p.approved for p in self.pairs)
        summary = (
            f"승인 {approved} / {len(self.pairs)}개    ·    확인 필요 {len(self.pending)}개"
            f"    ·    제외 {self.states.count('제외')}개    ·    승인 최고값 {sum(p.peak for p in self.pairs)}개"
        )
        if m.samples:
            summary += f"    ·    ADC {len(m.samples):,}개"
        if run and not a.sync.aligned(run):
            summary += "    /    동기화 없음"
        elif run and a.sync.lag_ms is None:
            summary += "    /    지연 미확정 · 0 ms 가정"
        self.subtitle.setText(summary)
        standalone = not m.samples and bool(run and run.status == "video_only")
        self.timeline.setVisible(bool(m.samples))
        self.signals.setCurrentIndex(1 if standalone else 0)
        self.graph_title.setText(
            "영상 판독 목록" if standalone else "시간별 센서값과 악력계 표시값"
        )
        self.locate.setEnabled(bool(m.movie and self.pairs))
        for b in self.zoom_buttons:
            b.setVisible(not standalone)
        self.table.clear()
        self.picker.blockSignals(True)
        self.picker.clear()
        for i, p in enumerate(self.pairs):
            status = self.states[i]
            if standalone:
                detail = p.reason.replace(" / 동기화 없음", "").replace("동기화 없음", "")
                self.table.addTopLevelItem(
                    W.QTreeWidgetItem(
                        [
                            p.reading_id,
                            fmt(p.t_read) + " 초",
                            fmt(p.display_kg, 2),
                            fmt(p.approved_kg, 2),
                            status + (f" · {detail}" if detail and not p.approved else ""),
                        ]
                    )
                )
            if self.only_pending.isChecked() and p.reading_id not in self.pending:
                continue
            kg = p.corrected_kg if p.corrected_kg is not None else p.display_kg
            self.picker.addItem(f"{p.reading_id}   {fmt(kg, 2)} kg   ·   {status}", i)
        self.picker.blockSignals(False)
        duration = run.duration_s if run else DURATION_S
        limits = self.chart.top.get_xlim() if keep_limits else None
        if not keep_limits and run and run.synthetic:
            limits = (duration / 2 - 2, duration / 2 + 2)
        self.chart.render(
            m.samples,
            self.pairs,
            limits,
            duration_s=duration,
            pending=self.pending if aligned else (),
        )
        self.update_intervals()
        editable = bool(run and not run.readonly)
        self.detail.setEnabled(bool(self.pairs))
        self.state.clear()
        self.position.clear()
        self.save.setEnabled(editable)
        self.batch.setEnabled(bool(batch_candidates(run, a, self.pairs)))
        if not editable or (self._batch_before and self._batch_before[0] is not a):
            self.clear_batch_undo()
        ready_to_export = standalone or (run and a.sync.aligned(run))
        self.export_btn.setEnabled(bool(ready_to_export and any(p.peak for p in self.pairs)))
        self.export_btn.setToolTip(
            "승인한 최고값만 저장합니다. ADC 회차는 LED 시각이 필요합니다.\n"
            "미확정 지연은 0 ms로 계산하고 CSV의 지연값은 빈칸으로 둡니다."
        )
        self.confirm.setChecked(a.sync.confirmed)
        self.confirm.setEnabled(bool(editable and a.sync.aligned(run) and run.training_candidate))
        self.confirm.setToolTip(
            "회차 전체의 정렬과 품질을 확인합니다. 표시 지연이 미확정이면 0 ms로 가정합니다."
            if self.confirm.isEnabled()
            else "정상 측정 회차에서 LED 점등과 소등 시각을 설정한 후 사용할 수 있습니다."
        )
        for b in (self.value, self.fix, self.exclude, self.restore, self.approve, self.unapprove):
            b.setEnabled(editable)
        self.main.preview_generation += 1
        self.lcd.setText("판독을 선택하세요")
        self.clear_frames()
        self.info.clear()
        self.result.clear()
        self.reason.clear()
        self.ocr_status.clear()
        self.advanced.hide()
        if self.pairs:
            if self.only_pending.isChecked():
                # Advance after a decision, wrapping past the last unresolved reading.
                index = next(
                    (
                        i
                        for i, p in enumerate(self.pairs)
                        if i >= index and p.reading_id in self.pending
                    ),
                    self.picker.itemData(0),
                )
            self.select(min(max(index, 0), len(self.pairs) - 1))

    def clear_batch_undo(self):
        self._batch_before = None
        self.batch_undo.setEnabled(False)
        self.batch_undo.hide()

    def open_batch(self):
        m = self.main
        if m.video.needs_analysis():
            return
        options = batch_candidates(
            m.run, m.analysis, self.pairs, self.pending if m.analysis.sync.clip else None
        )

        def show(crops=None):
            dialog = BatchReviewDialog(self, options, crops)
            dialog.accepted.connect(lambda: self.apply_batch(dialog.selected()))
            dialog.open()

        if options and m.movie and m.analysis.sync.clip:
            movie, data = m.movie, m.analysis
            frames = [opt.pair.frame for opt in options]
            m.busy(
                "LCD 비교 화면 준비 중",
                lambda _, stop: review_crops(movie, data, frames, stop),
                show,
            )
        elif options:
            show()

    def apply_batch(self, selected):
        m, a = self.main, self.main.analysis
        if not selected or m.run.readonly:
            return
        self._batch_before = (a, len(a.edits), a.sync.confirmed, m.dirty)
        for item in selected:
            a.change(item.pair.reading_id, "approve")
        m.dirty = True
        self.batch_undo.setEnabled(True)
        self.batch_undo.show()
        self.refresh(self.current_index(), True)
        m.message(f"{len(selected)}개 승인 · 저장 전입니다. 새 버전 저장으로 반영하세요.")

    def undo_batch(self):
        if not self._batch_before:
            return
        a, n, confirmed, dirty = self._batch_before
        self.clear_batch_undo()
        if a is self.main.analysis and not self.main.run.readonly:
            del a.edits[n:]
            a.sync.confirmed = confirmed
            self.main.dirty = dirty
            self.refresh(self.current_index(), True)
            self.main.message("마지막 일괄 승인을 취소했습니다.")

    def checked(self, checked):
        self.clear_batch_undo()
        self.main.analysis.sync.confirmed = checked
        self.main.dirty = True
        self.show_saved_state()

    def select(self, i):
        if not 0 <= i < len(self.pairs):
            return
        row_index = self.picker.findData(i)
        if row_index < 0 and self.only_pending.isChecked():
            self.only_pending.setChecked(False)
            self.refresh(i, True)
            return
        self.picker.blockSignals(True)
        self.picker.setCurrentIndex(row_index)
        self.picker.blockSignals(False)
        m = self.main
        p = self.pairs[i]
        self.overview.select(i)
        state = self.states[i]
        excluded = state == "제외"
        badge(self.state, state, " · 최고값" if p.peak else "")
        self.position.setText(f"{i + 1} / {len(self.pairs)}")
        self.previous.setEnabled(row_index > 0)
        self.next.setEnabled(row_index + 1 < self.picker.count())
        self.exclude.setVisible(not excluded)
        self.restore.setVisible(excluded)
        self.approve.setVisible(not p.approved and not excluded)
        self.unapprove.setVisible(p.approved)
        self.value.setEnabled(not m.run.readonly and not excluded)
        self.chart.select(p)
        if self.table.topLevelItemCount():
            self.table.blockSignals(True)
            self.table.setCurrentItem(self.table.topLevelItem(i))
            self.table.blockSignals(False)
        kg = p.corrected_kg if p.corrected_kg is not None else p.display_kg
        with C.QSignalBlocker(self.value):
            self.value.setValue(kg or 0)
        self.update_actions()
        self.result.setText(f"ADC {p.adc if p.adc is not None else '—'}   ↔   {fmt(kg, 2)} kg")
        span = (
            "—"
            if p.t_adc_ms is None
            else f"{(p.t_adc_ms - 50) / 1000:.3f} ~ {(p.t_adc_ms + 50) / 1000:.3f}초"
        )
        v = self.predictions[i]
        lag = (
            "0 ms 가정" if p.lag_ms is None and p.t_led_ms is not None else f"{fmt(p.lag_ms, 1)} ms"
        )
        self.info.setText(
            f"영상 {p.t_read:.3f}초   ·   보드 {fmt(p.t_adc_ms / 1000 if p.t_adc_ms is not None else None)}초   ·   원본 {fmt(p.display_kg, 2)} kg\n"
            f"LED 경과 {fmt(p.t_led_ms, 1)} ms   ·   지연 {lag}\n"
            f"ADC {span}   ·   {p.count}개   {p.window}\n"
            f"{v.source}     {fmt(v.kg, 2)} kg   {(v.model_id or '')[:8]}"
        )
        if self.table.topLevelItemCount():
            self.info.setText(
                f"보드 시각     {fmt(p.t_adc_ms / 1000 if p.t_adc_ms is not None else None)}초\n"
                f"영상 시각     {p.t_read:.3f}초    /    원본 {fmt(p.display_kg, 2)} kg\n영상 단독 · 학습 제외"
            )
            self.result.setText(f"{p.reading_id}     {fmt(kg, 2)} kg")
        pending = self.pending.get(p.reading_id)
        self.reason.setText(f"확인 필요 · {pending}" if pending else p.reason or "승인된 새 최고값")
        if pending and m.analysis.sync.clip:
            values = [
                v.corrected_kg if v.corrected_kg is not None else v.display_kg for v in self.pairs
            ]
            left = fmt(values[i - 1], 2) if i else "—"
            right = fmt(values[i + 1], 2) if i + 1 < len(values) else "—"
            self.reason.setText(f"확인 필요 · {pending}\n이전 {left} kg    /    다음 {right} kg")
        self.reason.setToolTip(self.reason.text() + ("\n" + p.reason if pending else ""))
        self.reason.setStyleSheet("color:#a35310" if pending else "")
        self.lcd.setText("영상 없음")
        self.clear_frames()
        m.preview_generation += 1
        records = m.analysis.frames
        record = record_for(records, self.photo_frame())
        available = not m.run.synthetic and bool(record or m.movie)
        self.advanced.setVisible(available)
        self.update_photo()
        if m.run.synthetic:
            self.show_frames({j: display(DemoMovie.kg(p.frame + j)) for j in range(-2, 3)})
        elif m.movie:
            movie, sync = m.movie, m.analysis.sync
            self.lcd.setText("LCD 불러오는 중")
            m.preview(lambda: thumbnails(movie, sync, p.frame, records), self.show_frames)

    def photo_frame(self):
        pair = self.pairs[self.current_index()]
        return self.main.analysis.photo_frames.get(pair.reading_id, pair.frame)

    def ocr_details(self):
        if 0 <= self.current_index() < len(self.pairs):
            show_details(self.main, self.photo_frame())

    def clear_frames(self):
        self.photos.clear()
        self.photo_label.clear()
        for f in self.frames:
            f.setIcon(G.QIcon())
            f.setText("")
            f.setChecked(False)
            f.setToolTip("")
            f.setEnabled(False)

    def show_frames(self, data):
        m = self.main
        selected = self.pairs[self.current_index()].frame
        for j, image in data.items():
            frame = selected + j
            if frame < 0 or (m.analysis.frames and not record_for(m.analysis.frames, frame)):
                continue
            pm = self.photos[j] = pixmap(image)
            thumb = self.frames[j + 2]
            small = pm.scaled(thumb.iconSize(), C.Qt.KeepAspectRatio, C.Qt.SmoothTransformation)
            icon = G.QIcon(small)
            icon.addPixmap(small, G.QIcon.Disabled)
            thumb.setIcon(icon)
            thumb.setText(f"F{frame:03d}")
            thumb.setEnabled(not m.run.readonly)
            thumb.setToolTip(
                "판독 시점의 사진으로 되돌리기"
                if j == 0
                else f"F{frame:03d}을 대표 사진으로 선택 · 판독값과 시각 유지"
            )
        self.update_photo()

    def update_photo(self):
        p = self.pairs[self.current_index()]
        frame = self.photo_frame()
        offset = frame - p.frame
        record = record_for(self.main.analysis.frames, frame)
        caption = f"대표 사진 F{frame:03d}"
        warning = ""
        if not self.main.movie:
            caption += "   ·   영상 연결 필요"
        elif self.main.run.readonly:
            caption += "   ·   읽기 전용"
        elif not offset:
            caption += "   ·   클릭 또는 Shift + ← → 로 변경"
        else:
            if record and record.get("margin"):
                warning = "측정 구간 밖"
            elif record and record.get("kg") is not None and record["kg"] != p.display_kg:
                warning = f"사진 OCR {record['kg']:.2f} kg"
            caption += f"   ·   판독 F{p.frame:03d} 유지" + (f"   ·   {warning}" if warning else "")
        self.photo_label.setText(caption)
        self.photo_label.setStyleSheet("color:#955000;" if warning else "")
        for j, f in enumerate(self.frames, start=-2):
            f.setChecked(bool(j == offset and j in self.photos))
        if offset in self.photos:
            self.lcd.setPixmap(
                self.photos[offset].scaled(347, 94, C.Qt.KeepAspectRatio, C.Qt.SmoothTransformation)
            )
        elif self.photos:
            self.lcd.setText("대표 사진을 불러올 수 없습니다")
        if not self.advanced.isHidden():
            show_status(self.ocr_status, record, self.main.analysis.sync)
        else:
            self.ocr_status.clear()

    def choose_photo(self, offset):
        m = self.main
        if self.current_index() < 0 or m.run.readonly or offset not in self.photos:
            return
        pair = self.pairs[self.current_index()]
        if m.analysis.set_photo(pair.reading_id, pair.frame + offset):
            self.clear_batch_undo()
            m.dirty = True
            self.show_saved_state()
            m.message(
                f"{pair.reading_id} 대표 사진 변경 · 판독값, 승인 상태와 ADC 매칭 유지 · 새 버전 저장으로 반영하세요."
            )
        self.update_photo()

    def update_actions(self):
        """Avoid silently discarding a typed correction with the ordinary approve button."""
        i = self.current_index()
        if i < 0 or i >= len(self.pairs):
            return
        p = self.pairs[i]
        original = p.corrected_kg if p.corrected_kg is not None else p.display_kg
        corrected = original is None or round(original, 2) != self.value.value()
        editable = not self.main.run.readonly and self.states[i] != "제외"
        self.approve.setEnabled(editable and not p.approved and not corrected)
        self.fix.setEnabled(editable and corrected)
        self.approve.setToolTip(
            "입력한 값은 ‘수정 승인’으로 반영하세요." if corrected else "현재 판독값을 승인합니다."
        )

    def change(self, action):
        i = self.current_index()
        if i < 0 or self.main.run.readonly:
            return
        self.clear_batch_undo()
        self.main.analysis.change(
            self.pairs[i].reading_id, action, self.value.value() if action == "correct" else None
        )
        self.main.dirty = True
        self.refresh(i, True)
        p = self.pairs[i]
        description = {"restore": "제외 취소", "unapprove": "승인 취소"}.get(action, self.states[i])
        value = f" {p.approved_kg:.2f} kg" if p.approved else ""
        self.main.message(
            f"{p.reading_id}{value} · {description} · 확인 필요 {len(self.pending)}개 남음 · 저장 전"
        )

    def evidence(self):
        i = self.current_index()
        r = self.main.analysis.readings[i]
        W.QMessageBox.information(
            self,
            "판독 근거",
            f"{r.reading_id}  {r.warning}\n{r.evidence}\n예상 출처  {self.predictions[i].source}   {self.predictions[i].model_id or ''}",
        )

    def export(self):
        path, _ = W.QFileDialog.getSaveFileName(
            self, "검토 결과 내보내기", "pairs.csv", "CSV (*.csv)"
        )
        if path:
            try:
                approved = [p for p in self.pairs if p.peak]
                write_csv(Path(path), Pair, approved)
                self.main.message(f"최고값 {len(approved)}개 저장 · {path}")
            except OSError as exc:
                self.main.message(f"새 파일명을 선택하세요 · {exc}")
