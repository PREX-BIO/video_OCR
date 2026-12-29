from bisect import bisect_left
from dataclasses import replace
from datetime import datetime

from PySide6 import QtCore as C
from PySide6 import QtWidgets as W

from .domain import Reading, Run, Sync
from .measurement import import_measurement
from .ocr_ui import LIGHT_MODES, ROI_MODES, record_for, show_details, show_status
from .protocol import DURATION_S
from .video import Movie, analyze, guide, reanalyze
from .widgets import FrameView, button, col, label, panel, pixmap, row, spin


class FrameSlider(W.QSlider):
    """Seek directly on a track click and retain native handle dragging."""

    def mousePressEvent(self, event):
        if event.button() == C.Qt.LeftButton:
            option = W.QStyleOptionSlider()
            self.initStyleOption(option)
            handle = self.style().subControlRect(
                W.QStyle.CC_Slider, option, W.QStyle.SC_SliderHandle, self
            )
            if not handle.contains(event.position().toPoint()):
                self.setValue(
                    W.QStyle.sliderValueFromPosition(
                        self.minimum(),
                        self.maximum(),
                        round(event.position().x() - handle.width() / 2),
                        self.width() - handle.width(),
                        option.upsideDown,
                    )
                )
                event.accept()
                return
        super().mousePressEvent(event)


class Video(W.QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        self.draft = None
        self.view = FrameView()
        self.view.chosen.connect(self.chosen)
        self.view.setFocusPolicy(C.Qt.ClickFocus)
        self.slider = FrameSlider(C.Qt.Horizontal)
        self.slider.setAccessibleName("영상 프레임")
        self.slider.setPageStep(10)
        self.slider.valueChanged.connect(self.seek)
        self.number = W.QSpinBox()
        self.number.setPrefix("F")
        self.number.setAccessibleName("원본 프레임 번호")
        self.number.setKeyboardTracking(False)
        self.number.setToolTip("원본 프레임 번호를 입력하고 Enter를 누르면 이동합니다.")
        self.number.valueChanged.connect(self.slider.setValue)
        self.number.editingFinished.connect(self.finish_number)
        self.frame = label("—")
        self.phase = label()
        self.previous = button("‹", lambda: self.step(-1))
        self.next_frame = button("›", lambda: self.step(1))
        for w, name in ((self.previous, "이전 프레임"), (self.next_frame, "다음 프레임")):
            w.setAccessibleName(name)
            w.setToolTip(name)
            w.setAutoRepeat(True)
            w.setFixedWidth(38)
        self.full = W.QCheckBox("원본 전체")
        self.full.setToolTip("저장한 여유 구간 밖까지 점등·소등 위치를 수정합니다.")
        self.full.toggled.connect(self.set_range)
        self.jump_on = button("점등 이동", lambda: self.jump(self.on))
        self.jump_off = button("소등 이동", lambda: self.jump(self.off))
        self.keep_led = W.QCheckBox("LED 시각 유지")
        self.keep_led.setToolTip(
            "선택하면 현재 점등·소등 시각을 사용합니다. 해제하면 원본에서 빨간 LED를 다시 찾습니다."
        )
        self.keep_led.clicked.connect(self.update_sync)
        self.duration = label()
        self.duration.setWordWrap(True)
        self.rotation = W.QComboBox()
        self.rotation.addItems(["0°", "90°", "180°", "270°"])
        self.rotation.activated.connect(self.rotate)
        self.backlight_mode, self.roi_mode = W.QComboBox(), W.QComboBox()
        for combo, options in ((self.backlight_mode, LIGHT_MODES), (self.roi_mode, ROI_MODES)):
            for code, text in options.items():
                combo.addItem(text, code)
            combo.currentIndexChanged.connect(self.mode_changed)
        self.backlight_mode.setToolTip(
            "LCD 숫자의 판독 방식입니다. 외부 LED와 독립적으로 처리합니다."
        )
        self.roi_mode.setToolTip(
            "카메라와 악력계가 움직이지 않는 경우 고정 ROI를 사용할 수 있습니다."
        )
        self.heading = label("영상 정렬", "heading")
        self.details = label()
        self.later = button("나중에 연결", lambda: main.goto(0))
        self.corrected = label("수평 보정 미리보기", "display")
        self.corrected.setFixedHeight(92)
        self.corrected.setAlignment(C.Qt.AlignCenter)
        self.detected = label(name="readout")
        self.detected.setWordWrap(True)
        self.ocr_status = label()
        self.advanced = button(
            "고급 분석", lambda: show_details(main, self.slider.value(), self.draft)
        )
        self.on, self.off = spin(-1, 86400, 5, " 초"), spin(-1, 86400, 5, " 초")
        self.lag = spin(-1, DURATION_S * 1000, 2, " ms")
        self.lag.setToolTip(
            "힘을 가한 뒤 숫자가 표시되기까지의 시간입니다. 모르면 미확정으로 두세요.\n"
            "검토와 학습에서는 0 ms로 가정하며, 직접 입력한 값은 회차 전체에 적용합니다."
        )
        for w, text in (
            (self.on, "LED 점등 시각"),
            (self.off, "LED 소등 시각"),
            (self.lag, "표시 지연"),
        ):
            w.setAccessibleName(text)
            w.setSpecialValueText("미확정")
            w.setValue(-1)
            w.valueChanged.connect(self.sync_change)
        self.lag.setSpecialValueText("미확정 · 0 ms 가정")
        self.hint = label()
        self.hint.setWordWrap(True)
        self.attach = button("영상 불러오기", lambda: self.choose(False), True)
        self.alone = button("영상만 열기", lambda: self.choose(True))
        self.discard = button("변경 취소", self.reset)
        self.apply = button("LED + LCD 자동 분석", self.analyze, True)
        self.to_review = button("신호 검토 ›", self.review)
        self.add_reading = button("현재 프레임 판독 추가", self.add)
        self.timing = panel(
            row(
                label("회차 전체", "metric"),
                None,
                self.keep_led,
                button("LED 영역", lambda: self.roi("led")),
            ),
            self.duration,
            self.timing_grid(),
            padding=14,
        )
        self.optical = panel(
            row(label("LCD 판독", "metric"), None, label("추가 회전"), self.rotation),
            row(label("백라이트"), self.backlight_mode),
            row(label("LCD 위치"), self.roi_mode),
            self.corrected,
            row(
                button("LCD 네 모서리", lambda: self.roi("lcd")),
                button("LCD 초기화", self.reset_roi),
            ),
            padding=14,
        )
        self.optical.layout().setSpacing(7)
        self.timing.layout().setSpacing(8)
        self.settings = W.QWidget()
        self.settings.setFixedWidth(360)
        actions = row(self.discard, self.apply)
        actions.setStretch(1, 1)
        self.settings.setLayout(col(self.timing, self.optical, self.hint, None, actions))
        self.settings.layout().setSpacing(9)
        self.controls = W.QWidget()
        self.controls.setLayout(
            col(
                row(self.detected, None, self.ocr_status, self.advanced),
                row(self.previous, self.slider, self.next_frame),
                row(
                    label("← →   1프레임     ·     Shift + ← →   10프레임"), None, self.add_reading
                ),
            )
        )
        self.status_line = W.QWidget()
        self.status_line.setLayout(
            row(label("프레임"), self.number, self.frame, self.phase, None, self.full)
        )
        preview = panel(self.status_line, self.view, self.controls)
        preview.layout().setStretch(1, 1)
        self.setLayout(
            col(
                row(self.heading, None, self.alone, self.later, self.attach, self.to_review),
                self.details,
                row(preview, self.settings),
            )
        )
        self.resetting = False

        # Arrow presses on the timeline, buttons or page should all have the
        # same result. Keep normal editing/navigation in other controls.
        for widget in (
            self.main,
            self,
            self.view,
            self.slider,
            *main.nav,
            *self.findChildren(W.QAbstractButton),
        ):
            widget.installEventFilter(self)

    def timing_grid(self):
        layout = W.QGridLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(7)
        for i, (field, title, jump) in enumerate(
            ((self.on, "점등", self.jump_on), (self.off, "소등", self.jump_off))
        ):
            jump.setToolTip(f"LED {title} 시각으로 이동")
            layout.addWidget(jump, i, 0)
            layout.addWidget(field, i, 1)
            stamp = button("현재로 설정", lambda target=field: self.stamp(target))
            stamp.setAccessibleName(f"현재 프레임을 {title} 시각으로 설정")
            stamp.setToolTip(stamp.accessibleName())
            layout.addWidget(stamp, i, 2)
        layout.addWidget(label("표시 지연"), 2, 0)
        layout.addWidget(self.lag, 2, 1)
        layout.addWidget(button("입력 해제", lambda: self.lag.setValue(-1)), 2, 2)
        layout.setColumnStretch(1, 1)
        return layout

    def eventFilter(self, target, event):
        if (
            event.type() == C.QEvent.KeyPress
            and self.isVisible()
            and self.isEnabled()
            and self.main.movie
            and event.key() in (C.Qt.Key_Left, C.Qt.Key_Right)
            and event.modifiers() in (C.Qt.NoModifier, C.Qt.ShiftModifier)
            and not isinstance(
                W.QApplication.focusWidget(), (W.QAbstractSpinBox, W.QLineEdit, W.QComboBox)
            )
        ):
            step = 10 if event.modifiers() == C.Qt.ShiftModifier else 1
            self.step(step if event.key() == C.Qt.Key_Right else -step)
            return True
        return super().eventFilter(target, event)

    def finish_number(self):
        if self.number.hasFocus():
            self.slider.setFocus()

    def showEvent(self, event):
        super().showEvent(event)
        # Quality can be confirmed in review without reopening this recording.
        if self.draft is None and self.measured() and self.main.analysis.sync.confirmed:
            self.keep_led.setChecked(True)
            self.update_sync()

    def choose(self, standalone):
        m = self.main
        if not m.may_leave():
            return
        target = None if standalone else m.run
        store = m.store
        previous = m.analysis
        path, _ = W.QFileDialog.getOpenFileName(
            self, "영상 열기", "", "동영상 (*.mov *.mp4 *.MOV *.MP4)"
        )
        if not path:
            return

        def process(emit, stop):
            movie = Movie.open(path, stop)
            cfg = Sync(video=movie.path)
            if target:
                same = previous.sync.video == movie.path
                if same:
                    cfg = replace(previous.sync)
                rev = import_measurement(
                    store, target, movie, cfg, emit, stop, previous=previous if same else None
                )
                return movie, target.run_id, rev
            result = analyze(movie, cfg, emit, stop)
            if stop():
                raise InterruptedError("분석 중단")
            run = Run(None, status="video_only", video=movie.path, reason="")
            store.create(run)
            rev = store.save(run.run_id, result)
            return movie, run.run_id, rev

        def loaded(result):
            movie, rid, rev = result
            if m.store is not store or (target and (not m.run or m.run.run_id != target.run_id)):
                m.message(f"원래 회차 {rid[:8]}에 영상 저장 완료")
                return
            m.open_run(rid, rev, movie)
            self.result_page()

        m.busy("영상 시각을 읽는 중", process, loaded, self.progress)

    def progress(self, i, total):
        if isinstance(i, str):
            self.main.message(f"{i}   ·   {total}")
        else:
            self.main.message(f"영상 판독 중   {i} / {total}")

    def result_page(self):
        m = self.main
        a = m.analysis
        readable = any(r.kg is not None for r in a.readings)
        aligned = a.sync.aligned(m.run)
        if m.samples and not aligned:
            state = "빨간 LED를 확인하세요. LED 영역을 지정하거나 점등·소등을 직접 맞추세요."
        elif not readable:
            state = "십의 자리까지 포함해 LCD 네 모서리를 지정하세요."
        elif not m.samples:
            state = "영상 단독 · ADC 대응 없음"
        else:
            state = f"자동 승인 {m.review.auto_count}개 · 확인 필요 {len(m.review.pending)}개"
        self.hint.setText(state)
        m.message(f"판독 {len(a.readings)}개 · {state}" if a.sync.period else state)
        m.goto(2 if readable and (not m.samples or aligned) else 1)

    def reset(self):
        m = self.main
        s = m.analysis.sync
        self.draft = None
        self.discard.setEnabled(False)
        self.resetting = True
        self.on.setMaximum(86400)
        self.off.setMaximum(86400)
        self.lag.setMaximum((m.run.duration_s if m.run else DURATION_S) * 1000)
        self.rotation.setCurrentIndex(s.rotation // 90)
        self.backlight_mode.setCurrentIndex(self.backlight_mode.findData(s.backlight_mode))
        self.roi_mode.setCurrentIndex(self.roi_mode.findData(s.roi_mode))
        waiting = bool(m.run and m.run.complete and not m.run.synthetic and not s.video)
        self.heading.setText("ADC 저장 완료 · 영상을 연결하세요" if waiting else "영상 정렬")
        self.details.setVisible(waiting)
        self.later.setVisible(waiting)
        if waiting:
            stamp = datetime.fromisoformat(m.run.created).astimezone().strftime("%Y-%m-%d %H:%M:%S")
            self.details.setText(
                f"{stamp}    /    회차 {m.run.run_id}    /    ADC {m.run.count:,}개"
            )
        self.corrected.setText("수평 보정 미리보기")
        self.detected.clear()
        self.ocr_status.clear()
        self.advanced.setVisible(bool(m.movie and m.run and not m.run.synthetic))
        self.on.setValue(s.t_on if s.t_on is not None else -1)
        self.off.setValue(s.t_off if s.t_off is not None else -1)
        self.lag.setValue(s.lag_ms if s.lag_ms is not None else -1)
        self.view.rois = {"lcd": s.lcd, "led": s.led}
        self.view.coords = []
        self.view.mode = None
        self.view.setEnabled(True)
        self.view.show_image(None)
        self.frame.setText("—")
        self.phase.clear()
        with C.QSignalBlocker(self.full):
            self.full.setChecked(False)
        self.set_range()
        self.slider.setValue(self.slider.minimum())
        self.jump(self.on)
        self.slider.setEnabled(bool(m.movie))
        if m.movie:
            self.on.setMaximum(m.movie.times[-1])
            self.off.setMaximum(m.movie.times[-1])
        else:
            self.on.setMaximum(86400)
            self.off.setMaximum(86400)
        self.attach.setEnabled(
            bool(m.run and not m.run.synthetic and not m.run.readonly and m.samples)
        )
        self.attach.setText("영상 변경" if m.movie else "영상 불러오기")
        self.attach.setObjectName("" if m.movie else "main")
        self.attach.style().polish(self.attach)
        self.alone.setEnabled(not m.demo)
        self.to_review.setVisible(bool(m.movie and m.analysis.readings))
        self.to_review.setEnabled(True)
        self.controls.setVisible(bool(m.movie))
        self.status_line.setVisible(bool(m.movie))
        self.add_reading.setEnabled(bool(m.movie and not m.run.readonly and not m.run.synthetic))
        self.settings.setVisible(bool(m.movie))
        self.settings.setEnabled(bool(m.movie and m.run and not m.run.readonly))
        self.timing.setVisible(bool(m.samples and m.movie and not m.run.synthetic))
        self.keep_led.setChecked(
            bool(
                self.measured()
                and (m.movie.review or s.confirmed or s.led_source != "red")
                and (s.t_on is not None or s.t_off is not None)
            )
        )
        self.update_sync()
        if waiting:
            self.view.setText(
                "휴대폰 촬영을 마친 뒤 ‘영상 불러오기’로 이 회차의 MOV 또는 MP4를 선택하세요."
            )
        if not m.run:
            self.view.setText(
                "‘영상만 열기’로 LCD를 검토하거나 ‘회차 열기 · 관리’에서 저장한 ADC 기록을 선택하세요."
            )
        if m.run and m.run.synthetic:
            self.settings.setDisabled(True)
        self.hint.setText("빈 십의 자리와 소수점까지 네 칸 모두 보여야 합니다.")
        if m.samples and m.movie and not m.run.synthetic:
            if not s.aligned(m.run):
                self.hint.setText(
                    "자동 분석이 어려우면 LED 영역을 지정하거나 두 시각을 직접 맞추세요."
                )
            elif s.clip and m.analysis.frames:
                source = {"red": "빨간 LED 자동 검출", "roi": "LED 영역 지정"}.get(
                    s.led_source, "시각 직접 지정"
                )
                self.hint.setText(
                    f"{source} · {s.t_off - s.t_on:.3f}초 · 보관 {len(m.analysis.frames)}프레임"
                )
        self.on.setToolTip("처음 켜진 프레임을 선택하고 ‘현재로 설정’을 누르세요.")
        self.off.setToolTip("처음 꺼진 프레임을 선택하고 ‘현재로 설정’을 누르세요.")
        self.resetting = False
        if m.movie and m.stack.currentIndex() == 1:
            self.seek(self.slider.value())

    def set_range(self):
        m = self.main
        movie = m.movie
        rows = m.analysis.frames
        measured = bool(movie and m.samples and not m.run.synthetic)
        clipped = measured and bool(m.analysis.sync.clip and rows)
        self.full.setVisible(clipped and not movie.review)
        if clipped and not self.full.isChecked():
            self.slider.setRange(rows[0]["frame"], rows[-1]["frame"])
        else:
            first = getattr(movie, "first", 0)
            self.slider.setRange(first, first + len(movie.times) - 1 if movie else 0)
        with C.QSignalBlocker(self.number):
            self.number.setRange(self.slider.minimum(), self.slider.maximum())
        self.update_position()

    def update_position(self):
        i = self.slider.value()
        with C.QSignalBlocker(self.number):
            self.number.setValue(i)
        self.previous.setEnabled(i > self.slider.minimum())
        self.next_frame.setEnabled(i < self.slider.maximum())
        if not self.main.movie:
            return
        exists = any(r.frame == i for r in self.main.analysis.readings)
        self.add_reading.setText("현재 판독 검토" if exists else "현재 프레임 판독 추가")
        t = self.video_time(i)
        self.frame.setText(f"{t:.4f} 초")
        on, off = self.on.value(), self.off.value()
        if self.main.samples and 0 <= on < off and not self.main.run.synthetic:
            # Edge widgets show five decimals. Match the tolerance used by jump().
            lit = on <= t + 0.000005 < off
            self.phase.setText(
                "LED 켜짐" if lit else ("점등 전" if t + 0.000005 < on else "소등 후")
            )
            self.phase.setStyleSheet("color:#00776a;font-weight:700;" if lit else "")
        else:
            self.phase.clear()

    def update_sync(self):
        m = self.main
        on, off = self.on.value(), self.off.value()
        self.jump_on.setEnabled(on >= 0)
        self.jump_off.setEnabled(off >= 0)
        self.update_position()
        if not self.measured():
            self.apply.setText("LCD 자동 판독")
            self.duration.setText("영상 길이와 보드 측정 시간을 확인하세요.")
            self.keep_led.hide()
            return
        self.keep_led.setVisible(on >= 0 or off >= 0)
        self.keep_led.setEnabled(not m.movie.review)
        self.apply.setText(
            "LED 유지 · LCD 판독" if self.keep_led.isChecked() else "LED + LCD 자동 분석"
        )
        self.duration.setStyleSheet("")
        if on >= 0 and off >= 0:
            seconds = m.run.led_us / 1e6
            self.duration.setText(f"점등 {off - on:.3f}초    ·    보드 기록 {seconds:.3f}초")
            if abs(off - on - seconds) > 0.25:
                self.duration.setStyleSheet("color:#a35310")
        elif (self.draft or m.analysis.sync).led_source == "roi":
            self.duration.setText("지정한 LED 영역에서 점등·소등을 찾습니다.")
        else:
            self.duration.setText("LCD 왼쪽 위의 빨간 LED를 먼저 찾습니다.")

    def jump(self, widget):
        movie = self.main.movie
        if movie and self.main.samples and not self.main.run.synthetic and widget.value() >= 0:
            self.slider.setValue(
                getattr(movie, "first", 0) + bisect_left(movie.times, widget.value() - 0.000005)
            )

    def video_time(self, index):
        movie = self.main.movie
        return movie.times[index - getattr(movie, "first", 0)]

    def seek(self, i):
        m = self.main
        if self.resetting or not m.movie:
            return
        self.update_position()
        movie, cfg = m.movie, replace(self.draft or m.analysis.sync)
        if m.run.synthetic:
            image = movie.at(i)
            self.view.show_image(image)
            self.corrected.setPixmap(
                pixmap(image[85:245, 145:415].copy()).scaledToHeight(94, C.Qt.SmoothTransformation)
            )
            self.detected.setText(f"합성 LCD    {movie.kg(i):.2f} kg")
            return
        if self.sender() is self.slider:
            self.view.coords = []
        # Never mix points picked on a stale preview with the next frame's PTS.
        self.view.setEnabled(False)
        manual_pending = cfg.roi_mode == "manual" and not cfg.lcd
        self.advanced.setEnabled(not manual_pending)
        record = record_for(m.analysis.frames, i) if self.draft is None else None
        if record:
            show_status(self.ocr_status, record, cfg)
        else:
            self.ocr_status.clear()
        self.detected.setText("LCD 불러오는 중")

        def load():
            if manual_pending:
                return movie.at(i, cfg.rotation), None, [], "네 모서리 지정 필요", None
            return guide(movie, cfg, i, record, include_record=True)

        m.preview(load, self.show_guide)

    def show_guide(self, result):
        frame, crop, points, description, record = result
        self.view.rois["lcd"] = points
        self.view.show_image(frame)
        self.view.setEnabled(True)
        self.detected.setText("LCD    " + description)
        show_status(self.ocr_status, record, self.draft or self.main.analysis.sync)
        if crop is None:
            self.corrected.setText("네 모서리 지정 필요")
        else:
            self.corrected.setPixmap(
                pixmap(crop).scaled(315, 96, C.Qt.KeepAspectRatio, C.Qt.SmoothTransformation)
            )

    def step(self, n):
        self.slider.setValue(self.slider.value() + n)

    def stamp(self, w):
        # Both markers denote the first frame in the new state.
        i = self.slider.value()
        t = self.video_time(i)
        if i > getattr(self.main.movie, "first", 0):
            t = (t + self.video_time(i - 1)) / 2
        w.setValue(t)

    def sync_change(self):
        if self.resetting:
            return
        self.main.review.clear_batch_undo()
        m = self.main
        if self.sender() in (self.on, self.off) and self.measured():
            s = self.edit_areas()
            s.led_source = "manual"
            self.keep_led.setChecked(self.on.value() >= 0 or self.off.value() >= 0)
            self.hint.setText(
                "수정한 시각으로 다시 판독하세요. ‘LED 시각 유지’를 해제하면 빨간 LED를 다시 찾습니다."
            )
        else:
            s = self.draft or m.analysis.sync
        for field, widget in [("t_on", self.on), ("t_off", self.off), ("lag_ms", self.lag)]:
            if self.sender() is widget:
                setattr(s, field, widget.value() if widget.value() >= 0 else None)
        s.confirmed = False
        self.update_sync()
        if self.draft is None:
            self.main.dirty = True
            if self.sender() is self.lag:
                status = "미확정 · 0 ms 가정" if s.lag_ms is None else f"{s.lag_ms:g} ms"
                m.message(f"회차 전체 표시 지연 {status} · 신호 검토에서 저장하세요.")

    def edit_areas(self):
        # The saved readings must keep their original transform until OCR succeeds.
        if self.draft is None:
            self.draft = replace(self.main.analysis.sync, confirmed=False)
            self.discard.setEnabled(True)
            self.to_review.setEnabled(False)
            if self.measured() and self.draft.aligned(self.main.run):
                # Changing only LCD parameters should keep the current time base.
                self.keep_led.setChecked(True)
                self.update_sync()
        return self.draft

    def mode_changed(self):
        if self.resetting:
            return
        s = self.edit_areas()
        s.backlight_mode = self.backlight_mode.currentData()
        s.roi_mode = self.roi_mode.currentData()
        if self.sender() is self.roi_mode:
            if s.roi_mode == "auto":
                self.reset_roi()
                return
            self.view.mode = None
            self.view.coords = []
            if not s.lcd:
                s.reference = self.slider.value()
        self.seek(self.slider.value())
        if s.roi_mode == "manual" and not s.lcd:
            self.roi("lcd")
        elif s.roi_mode == "fixed" and not s.lcd:
            self.hint.setText("자동 검출한 위치를 고정합니다. 네 모서리를 직접 지정해도 됩니다.")
        else:
            self.hint.setText("설정을 변경했습니다. 아래 버튼으로 다시 판독하세요.")

    def needs_analysis(self):
        if self.draft is None:
            return False
        self.main.message(
            f"영상 설정이 변경되었습니다. ‘{self.apply.text()}’ 또는 ‘변경 취소’를 누르세요."
        )
        return True

    def rotate(self, index):
        sync = self.edit_areas()
        if sync.led and self.view.image:
            turns = (index - sync.rotation // 90) % 4
            w, h = self.view.image.width(), self.view.image.height()
            roi = sync.led
            for _ in range(turns):
                roi = [[h - 1 - y, x] for x, y in roi]
                w, h = h, w
            self.view.rois["led"] = sync.led = roi
        sync.rotation = index * 90
        self.reset_roi()

    def reset_roi(self):
        self.view.mode = None
        self.view.coords = []
        self.chosen("lcd", [])
        self.view.repaint_frame()
        self.hint.setText("영역을 초기화했습니다. 숫자 자동 탐색을 사용합니다.")

    def roi(self, name):
        self.view.coords = []
        self.view.mode = name
        self.hint.setText(
            "LED의 대각선 두 모서리를 선택하세요."
            if name == "led"
            else "빈 십의 자리를 포함한 네 칸을 좌상 → 우상 → 우하 → 좌하 순으로 지정하세요."
        )

    def chosen(self, name, coords):
        self.view.rois[name] = coords
        s = self.edit_areas()
        setattr(s, name, coords)
        if name == "lcd":
            if not coords:
                s.roi_mode = "auto"
            elif s.roi_mode != "fixed":
                s.roi_mode = "manual"
            with C.QSignalBlocker(self.roi_mode):
                self.roi_mode.setCurrentIndex(self.roi_mode.findData(s.roi_mode))
            s.reference = self.slider.value()
            self.seek(self.slider.value())
        else:
            self.on.setValue(-1)
            self.off.setValue(-1)
            s.led_source = "roi"
            self.keep_led.setChecked(False)
            self.update_sync()
        self.hint.setText(f"{name.upper()} 영역을 지정했습니다. 아래 버튼으로 다시 판독하세요.")

    def measured(self):
        m = self.main
        return bool(
            m.movie
            and m.samples
            and m.run.led_us
            and not m.run.synthetic
            and m.movie.times[-1] - m.movie.times[0] >= m.run.led_us / 1e6 - 0.25
        )

    def analyze(self):
        m = self.main
        run_id, store, previous, movie = m.run.run_id, m.store, m.analysis, m.movie
        cfg = replace(self.draft or previous.sync)
        measured = self.measured()
        manual_roi = cfg.led_source == "roi" and cfg.t_on is None and cfg.t_off is None
        if measured and not movie.review and not self.keep_led.isChecked() and not manual_roi:
            cfg.led, cfg.t_on, cfg.t_off, cfg.led_source = [], None, None, ""
        elif measured and not manual_roi and not cfg.aligned(m.run):
            m.message("점등·소등 시각을 모두 지정하거나 ‘LED 시각 유지’를 해제하세요.")
            return
        if cfg.roi_mode == "manual" and not cfg.lcd:
            if self.view.mode != "lcd":
                self.roi("lcd")
            m.message("자동 검출로 전환하거나 LCD 네 모서리를 지정하세요.")
            return
        led_us = m.run.led_us
        run = m.run

        def process(emit, stop):
            if measured:
                return import_measurement(store, run, movie, cfg, emit, stop, previous=previous)
            a = reanalyze(movie, cfg, previous, emit, stop, led_us=led_us)
            if stop():
                raise InterruptedError("분석 중단")
            return store.save(run_id, a)

        def finished(rev):
            if m.store is store and m.run and m.run.run_id == run_id:
                m.open_run(run_id, rev, movie)
                self.result_page()

        m.busy(
            "측정 구간 확인 중" if measured else "영상 판독 중", process, finished, self.progress
        )

    def add(self):
        if self.needs_analysis():
            return
        m = self.main
        i = self.slider.value()
        cfg = m.analysis.sync
        if cfg.clip and not cfg.t_on <= self.video_time(i) < cfg.t_off:
            m.message("시각 보정용 프레임입니다. 점등·소등 시각을 먼저 수정하세요.")
            return
        if not any(r.frame == i for r in m.analysis.readings):
            m.review.clear_batch_undo()
            m.analysis.readings.append(
                Reading(
                    i, self.video_time(i), None, "사용자가 지정한 원본 프레임", "수동 판독 필요"
                )
            )
            m.analysis.readings.sort(key=lambda r: r.frame)
            m.analysis.sync.confirmed = False
            m.dirty = True
        m.goto(2)
        m.review.select(next(k for k, p in enumerate(m.review.pairs) if p.frame == i))

    def review(self):
        if self.off.value() >= 0 and self.on.value() >= self.off.value():
            self.main.message("소등 시각은 점등 시각보다 늦어야 합니다.")
            return
        if self.draft is not None and self.measured():
            self.analyze()
            return
        self.main.goto(2)
