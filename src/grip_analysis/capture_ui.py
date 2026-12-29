from math import ceil
from time import monotonic

from PySide6 import QtCore as C
from PySide6 import QtWidgets as W
from serial.tools.list_ports import comports

from . import protocol as spec
from .domain import RUN_NAME_LIMIT, Conditions
from .plots import Charts
from .preview import live
from .receiver import connect
from .widgets import RunNameEdit, button, col, label, panel, row


class Capture(W.QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        self.receiver = None
        self.last_run_id = None
        self.timer = C.QTimer(self, interval=25)
        self.timer.setTimerType(C.Qt.PreciseTimer)
        self.timer.timeout.connect(self.countdown)
        self.deadline = None
        self._pending_name = ""
        self.clock = monotonic
        self.cancel = button("취소", self.abort)
        self.cancel.hide()
        form = W.QFormLayout()
        self.run_name = RunNameEdit()
        self.run_name.setPlaceholderText("선택 입력 · 예) 오른손 1차")
        self.run_name.setToolTip(f"이번 회차만 구분하는 이름입니다. 최대 {RUN_NAME_LIMIT}자")
        form.addRow("회차 이름", self.run_name)
        self.fields = [W.QLineEdit() for _ in range(4)]
        for text, example, w in zip(
            ["센서 ID", "저항", "전원", "장착 조건"],
            [spec.SENSOR, spec.RESISTANCE, "실제 전압 입력", "예) 고정 위치 A"],
            self.fields,
        ):
            w.setPlaceholderText(example)
            form.addRow(text, w)
        self.fields[0].setText(spec.SENSOR)
        self.fields[1].setText(spec.RESISTANCE)
        self.ports = W.QComboBox()
        self.ports.setMinimumContentsLength(14)
        self.ports.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.scan = button("포트 찾기", self.search)
        self.link = button("연결", self.toggle)
        self.start = button("측정 시작", self.measure, True)
        self.start.setEnabled(False)
        self.state = label("연결 대기")
        self.state.setWordWrap(True)
        self.counter = label(
            f"0.000 / {spec.DURATION_S}초    ·    0  /  {spec.SAMPLE_COUNT}", "metric"
        )
        self.progress = W.QProgressBar()
        self.progress.setRange(0, spec.DURATION_US)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(8)
        self.progress.setAccessibleName("보드 측정 진행 시간")
        self.prediction = label("예상 kg  —")
        self.chart = Charts(live=True)
        self.form = panel(
            label("측정 조건", "metric"),
            form,
            label(f"{spec.BOARD}  ·  {spec.BAUD_RATE} baud / 8N1"),
            label(
                f"센서 {spec.ADC_PIN}   /   LED {spec.LED_PIN}   /   수동 부저 {spec.BUZZER_PIN}"
            ),
            row(self.ports, self.scan),
            self.link,
            self.state,
            None,
            self.cancel,
            self.start,
        )
        self.form.setFixedWidth(350)
        live_panel = panel(row(self.counter, None, self.prediction), self.progress, self.chart)
        live_panel.layout().setStretch(2, 1)
        self.setLayout(
            col(
                row(
                    label("새 회차 기록", "heading"),
                    None,
                    label(
                        f"{spec.SAMPLE_RATE} Hz    /    {spec.DURATION_S}초    /    규격 {spec.PROTOCOL_VERSION}"
                    ),
                ),
                label("악력계 숫자와 LED가 함께 보이도록 휴대폰 촬영을 먼저 시작하세요."),
                row(self.form, live_panel),
            )
        )
        if main.demo:
            self.form.setDisabled(True)
            self.state.setText("데모에서는 실기기 연결을 사용하지 않습니다.")

    def search(self):
        self.ports.clear()
        self.ports.addItems([p.device for p in comports()])
        self.ports.setCurrentIndex(-1)
        self.ports.setPlaceholderText("포트 선택" if self.ports.count() else "포트 없음")

    def toggle(self):
        if self.receiver:
            self._clear_countdown()
            self.receiver.close()
            self.connected(None)
        elif path := self.ports.currentText():
            self.main.busy(
                "보드 준비 확인 중", lambda *_: connect(path), self.connected, cancellable=False
            )
        else:
            self.main.message("포트를 찾아 선택하세요.")

    def connected(self, receiver):
        self.receiver = receiver
        self.state.setText("준비 완료" if receiver else "연결 대기")
        self.ports.setDisabled(bool(receiver))
        self.scan.setDisabled(bool(receiver))
        self.link.setText("연결 해제" if receiver else "연결")
        self.ready()

    def ready(self):
        self.start.setDisabled(True)
        if not self.receiver or self.deadline is not None:
            return False
        try:
            self.receiver.check_port()
            self.main.store.check_writable()
        except OSError as exc:
            self.state.setText(f"준비 실패 · {exc}")
            return False
        self.start.setEnabled(True)
        return True

    def _clear_countdown(self):
        self.timer.stop()
        self.deadline = None
        self._pending_name = ""
        self.cancel.hide()
        for field in (self.run_name, *self.fields):
            field.setEnabled(True)

    def abort(self):
        self._clear_countdown()
        self.state.setText("시작 취소")
        self.ready()

    def measure(self):
        if self.main.worker or not self.ready() or not self.main.may_leave():
            return
        try:
            self.conditions = Conditions(*(e.text().strip() for e in self.fields))
        except ValueError as exc:
            self.main.message(str(exc))
            return
        self._pending_name = self.run_name.committed_text()
        self.start.setDisabled(True)
        self.cancel.show()
        for field in (self.run_name, *self.fields):
            field.setDisabled(True)
        self.deadline = self.clock() + spec.COUNTDOWN_S
        self.timer.start()
        self.countdown()

    def countdown(self):
        if self.deadline is None:
            return
        try:
            self.receiver.check_port()
        except OSError as exc:
            self.toggle()
            self.state.setText(f"시작 취소 · {exc}")
            return
        remaining = self.deadline - self.clock()
        if remaining > 0:
            self.state.setText(f"{ceil(remaining)}초 후 측정을 시작합니다")
            return
        name = self._pending_name
        self._clear_countdown()
        if self.main.worker or not self.ready():
            return
        store, receiver, conditions = self.main.store, self.receiver, self.conditions
        try:
            model_id = store.pinned(conditions)
            self.snapshot = store.model(model_id) if model_id else None
        except (OSError, ValueError) as exc:
            self.state.setText(f"모델을 확인하세요 · {exc}")
            return
        self.update_live([], "측정 준비")
        self.main.busy(
            "수신 중",
            lambda emit, stop: receiver.acquire(
                store, conditions, emit, stop, model_id=model_id, name=name
            ),
            self.finished,
            self.update_live,
        )

    def update_live(self, samples, state):
        self.state.setText(state)
        self.chart.render(samples, [])
        elapsed_us = samples[-1].elapsed_us if samples else 0
        self.progress.setValue(elapsed_us)
        self.counter.setText(
            f"{elapsed_us / 1e6:.3f} / {spec.DURATION_S}초    ·    {len(samples):,}  /  {spec.SAMPLE_COUNT}"
        )
        kg = live(self.snapshot, self.conditions, samples)
        self.prediction.setText(
            f"예상 {kg:.2f} kg  ·  {self.snapshot['model_id'][:8]}"
            if kg is not None
            else "예상 kg  —"
        )

    def clear_result(self):
        self.last_run_id = None
        self.chart.render([], [])
        self.progress.setValue(0)
        self.counter.setText(f"0.000 / {spec.DURATION_S}초    ·    0  /  {spec.SAMPLE_COUNT}")
        self.prediction.setText("예상 kg  —")
        self.state.setText("준비 완료" if self.receiver else "연결 대기")

    def finished(self, run):
        self.last_run_id = run.run_id
        self.run_name.clear()
        if not self.receiver.usable:
            self.toggle()
        if run.complete:
            self.progress.setValue(spec.DURATION_US)
            self.counter.setText(
                f"LED {run.led_us / 1e6:.3f}초    ·    {run.count}  /  {spec.SAMPLE_COUNT}"
            )
        self.state.setText(run.reason or "저장 완료")
        self.main.open_run(run.run_id)
        self.main.message(run.reason or "ADC 저장 완료 · 영상을 연결하세요")
