"""Inspect a saved calibration or one of its candidates without activating it."""

import itertools
from pathlib import Path

from PySide6 import QtCore as C
from PySide6 import QtWidgets as W

from .model_plot import ModelPlot, TimelinePlot
from .model_results import ROLES, export_result, nearest_code, reversals
from .preview import HISTORY_COUNT, MODEL_NAMES, predict
from .protocol import ADC_MAX
from .single_fit import MAX_KG
from .widgets import button, col, label, row, run_label, spin


def force(kg):
    return "—" if kg is None else f"{kg:.3f} kgf"


def model_info(model, settings):
    kind = model["kind"]
    if kind in ("torch", "torch_history"):
        layers = model["layers"]
        dims = [len(layers[0][0][0]), *[len(bias) for _, bias in layers]]
        n = sum((a + 1) * b for a, b in itertools.pairwise(dims))
        if kind == "torch_history" and "ordered_curve" in model:
            n += len(model["ordered_curve"]["y"])
        ml = settings.get("ml") or {}
        text = f"CPU  ·  {' → '.join(map(str, dims))}  ·  파라미터 {n}개"
        if ml.get("epochs"):
            text += f"  ·  {ml['epochs']} epoch"
        if kind == "torch_history":
            text += f"  ·  중앙값 + 직전 {HISTORY_COUNT}개"
            text += "  ·  단조 제약 켬" if "ordered_curve" in model else "  ·  단조 제약 끔"
        elif "ordered_curve" in model:
            text += "  ·  단조 보정"
        return text
    if kind == "log":
        return f"kgf = {model['c']:.6g} × (exp(ADC / {model['b']:.6g}) − 1)"
    if "ordered_curve" in model:
        return f"기준점 {len(model['ordered_curve']['x'])}개  ·  구간 선형 + 단조 보정"
    return f"기준점 {len(model['x'])}개  ·  " + (
        "단조 증가 제약" if kind == "isotonic" else "ADC 구간별 선형 보간"
    )


class ModelViewer(W.QWidget):
    def __init__(self, main, expanded=False):
        super().__init__()
        self.main = main
        self.result = None
        self.kind = None
        self.series = []
        self.points = []
        self.curve = []
        self.method = W.QComboBox()
        self.method.setMinimumWidth(166)
        self.method.setAccessibleName("표시할 모델")
        self.method.setToolTip(
            "현재 그래프에 표시할 방식을 고릅니다. 채택된 모델과 적용 상태는 유지됩니다."
        )
        self.mode = W.QComboBox()
        self.mode.addItems(["ADC–kgf 관계", "시간별 추정"])
        self.mode.setAccessibleName("추정 그래프")
        self.graph = ModelPlot()
        self.timeline = TimelinePlot()
        self.stack = W.QStackedWidget()
        self.empty = label("저장한 모델을 하나 선택하면 추정 결과를 표시합니다.")
        self.empty.setAlignment(C.Qt.AlignCenter)
        self.empty.setWordWrap(True)
        for widget in (self.empty, self.graph, self.timeline):
            self.stack.addWidget(widget)
        self.stack.setMinimumSize(310, 175)
        self.stack.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Expanding)
        self.metrics = label()
        self.metrics.setWordWrap(True)
        self.info = label()
        self.info.setWordWrap(True)
        self.relation = W.QWidget()
        self.direction = W.QComboBox()
        self.direction.addItems(["ADC → kgf", "kgf → 근사 ADC"])
        self.direction.setAccessibleName("환산 방향")
        self.adc = spin(0, ADC_MAX, 0)
        self.adc.setSingleStep(1)
        self.adc.setValue(642)
        self.adc.setAccessibleName("모델 조회 ADC")
        self.kg = spin(0, MAX_KG, 2, " kgf")
        self.kg.setValue(1)
        self.kg.setAccessibleName("근사 ADC 조회용 힘")
        self.kg.setToolTip(
            "모델의 예측값이 가장 가까운 정수 ADC를 찾습니다. 여러 값이 가능하면 가장 작은 코드를 표시합니다."
        )
        self.compare = W.QCheckBox("로그식 비교")
        self.adc_zoom = W.QCheckBox("ADC축 확대")
        self.adc_zoom.setToolTip("체크하면 확대와 이동을 양쪽 축에 적용합니다.")
        self.adc_zoom.toggled.connect(self.graph.enable_adc_zoom)
        self.graph.restored.connect(lambda: self.adc_zoom.setChecked(False))
        self.answer = label("—", "metric")
        self.relation.setLayout(
            row(self.direction, self.adc, self.kg, self.answer, None, self.adc_zoom, self.compare)
        )
        self.run_box = W.QComboBox()
        self.run_box.setAccessibleName("시간별 추정 회차")
        self.run_box.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.run_box.setMinimumContentsLength(14)
        self.run_box.setMaximumWidth(285)
        self.run_box.setToolTip(
            "같은 센서와 장착 조건의 측정 회차입니다. 괄호 안은 이 모델의 학습에 사용한 역할입니다."
        )
        self.track = W.QWidget()
        self.position = W.QSlider(C.Qt.Horizontal)
        self.position.setAccessibleName("측정 시점 또는 승인점")
        self.readout = label("—", "readout")
        self.readout.setMinimumWidth(268)
        self.readout.setWordWrap(True)
        self.track.setLayout(row(self.run_box, self.position, self.readout))
        self.save = button("CSV 저장", self.export)
        self.expand = button("크게 보기", self.enlarge)
        self.expand.setVisible(not expanded)
        self.zoom_in = button("＋", lambda: self.plot.zoom(0.65))
        self.zoom_out = button("−", lambda: self.plot.zoom(1.55))
        self.zoom_in.setAccessibleName("그래프 확대")
        self.zoom_out.setAccessibleName("그래프 축소")
        self.reset = button("전체", lambda: self.plot.show_all())
        self.reset.setToolTip("그래프의 확대와 이동을 초기화합니다.")
        self.bar = W.QWidget()
        self.bar.setLayout(
            row(
                self.method,
                self.mode,
                None,
                self.zoom_in,
                self.zoom_out,
                self.reset,
                self.expand,
                self.save,
            )
        )
        layout = col(self.bar, self.metrics, self.stack, self.relation, self.track, self.info)
        layout.setSpacing(5)
        layout.setStretch(2, 1)
        self.setLayout(layout)
        self.method.currentIndexChanged.connect(self.change_model)
        self.mode.currentIndexChanged.connect(self.render)
        self.run_box.currentIndexChanged.connect(self.render)
        self.adc.valueChanged.connect(self.lookup)
        self.kg.valueChanged.connect(self.lookup)
        self.direction.currentIndexChanged.connect(self.lookup)
        self.compare.toggled.connect(self.render)
        self.position.valueChanged.connect(self.inspect)
        self.graph.adc_chosen.connect(self.choose_adc)
        self.graph.point_chosen.connect(self.position.setValue)
        self.timeline.time_chosen.connect(self.choose_time)
        self.load(None)

    @property
    def plot(self):
        return self.timeline if self.mode.currentIndex() else self.graph

    def load(self, result, kind=None, rid=None, mode=None):
        self.result = result
        self.series, self.curve, self.points = [], [], []
        self.kind = None
        self.bar.setVisible(bool(result))
        self.metrics.setVisible(bool(result))
        self.info.setVisible(bool(result))
        with C.QSignalBlocker(self.method), C.QSignalBlocker(self.run_box):
            self.method.clear()
            self.run_box.clear()
            if not result:
                self.unavailable("저장한 모델 하나를 선택하면 추정 그래프가 나타납니다.")
                self.graph.clear()
                self.timeline.clear()
                return
            for key in result.candidates:
                tag = "채택" if key == result.winner else "후보"
                self.method.addItem(f"{tag} · {MODEL_NAMES[key]}", key)
            self.method.setCurrentIndex(max(0, self.method.findData(kind or result.winner)))
            for key, run in result.runs.items():
                role = ROLES[result.roles.get(key, "unused")]
                self.run_box.addItem(f"{run_label(run)} ({role})", key)
            if rid in result.runs:
                self.run_box.setCurrentIndex(self.run_box.findData(rid))
        if mode is None:
            mode = int(self.method.currentData() == "torch_history" and bool(result.runs))
        self.change_model(mode=mode)

    def change_model(self, *_args, mode=None):
        if not self.result:
            return
        # Keep the same sample when comparing candidates on one recording.
        sample = self.position.value() if self.series else None
        kind = self.kind = self.method.currentData()
        model = self.result.candidates[kind]
        with C.QSignalBlocker(self.mode):
            if mode is not None:
                self.mode.setCurrentIndex(mode)
            elif kind == "torch_history" and self.result.runs:
                self.mode.setCurrentIndex(1)
            elif self.mode.currentIndex() == 1 and not self.result.runs:
                self.mode.setCurrentIndex(0)
        try:
            self.points, self.curve = [], []
            self.points = self.result.points(kind)
            self.curve = self.result.curve(kind)
            self.compare.setVisible(kind != "log" and "log" in self.result.candidates)
            self.model_description = model_info(model, self.result.snapshot["settings"])
            title, score = self.result.score(kind)
            training = [p for p in self.points if p["role"] == "train"]
            head = f"ADC {model['low']:g}–{model['high']:g}"
            if training:
                head += f"   ·   학습 {len({p['run_id'] for p in training})}회 {len(training)}점"
            if score and score.get("mae") is not None:
                head += f"   ·   {title} MAE {score['mae']:.3f} kgf"
                if score.get("r2") is not None:
                    head += f"   ·   R² {score['r2']:.3f}"
                if score.get("total"):
                    head += f"   ·   평가 {score['evaluated']}/{score['total']}점"
            self.metrics.setText(head)
            self.metrics.setToolTip(
                "그래프는 저장된 모델의 추정값입니다. 교차검증 점수는 각 검증 대상 회차를 제외하고 학습한 결과입니다."
            )
            self.render()
            if sample is not None and self.series:
                self.position.setValue(sample)
        except (KeyError, TypeError, ValueError, IndexError, ArithmeticError):
            self.metrics.clear()
            self.info.clear()
            self.unavailable("선택한 모델의 가중치와 학습 기록을 확인하세요.")

    def unavailable(self, text):
        self.info.clear()
        self.stack.setCurrentWidget(self.empty)
        self.empty.setText(text)
        self.save.setEnabled(False)
        for w in (self.relation, self.track, self.zoom_in, self.zoom_out, self.reset):
            w.hide()
        self.answer.setText("—")

    def render(self, *_args):
        if self.kind is None:
            return
        timeline = self.mode.currentIndex() == 1
        history = self.kind == "torch_history"
        self.series = []
        if timeline:
            rid = self.run_box.currentData()
            if rid is None:
                self.unavailable(
                    "동일 조건의 ADC 원본이 있는 회차가 없습니다. ADC–kgf 관계에서 저장된 결과를 보세요."
                )
                return
            try:
                self.series = self.result.timeline(self.kind, rid)
            except (OSError, ValueError, KeyError, TypeError, IndexError, ArithmeticError):
                self.series = []
            if not self.series:
                self.unavailable("선택한 회차의 ADC 기록을 확인하세요.")
                self.run_box.show()
                self.track.show()
                self.position.hide()
                self.readout.clear()
                return
            self.timeline.draw_timeline(self.series)
        else:
            if history and not self.points:
                self.unavailable(
                    "시계열 입력이 저장된 관측점이 없습니다. 시간별 추정에서 회차를 선택하세요."
                )
                return
            baseline = (
                self.result.candidates.get("log")
                if self.compare.isChecked() and not history and self.kind != "log"
                else None
            )
            self.graph.draw_relation(
                self.result.candidates[self.kind], self.points, compare=baseline
            )
        self.stack.setCurrentWidget(self.plot)
        count, total = (
            reversals(self.series, "median") if timeline else reversals(self.points, "adc")
        )
        diagnostic = f"  ·  역전 {count}/{total}쌍" if total else ""
        self.info.setText(self.model_description + diagnostic)
        source = "연속 표본" if timeline else "연속 승인점"
        self.info.setToolTip(
            f"같은 회차의 {source} 중 두 추정값이 모두 있고 입력 ADC 중앙값이 올라간 쌍을 비교합니다. "
            "그중 추정 kgf가 내려간 횟수가 역전입니다. 현재 저장 모델의 그래프 기준입니다."
        )
        self.save.setEnabled(True)
        for w in (self.zoom_in, self.zoom_out, self.reset):
            w.show()
        self.relation.setVisible(not (timeline or history))
        self.track.setVisible(timeline or history)
        self.run_box.setVisible(timeline)
        self.position.show()
        if timeline or history:
            self.answer.setText("—")
            rows = self.series if timeline else self.points
            ok = [i for i, s in enumerate(rows) if s["predicted"] is not None]
            with C.QSignalBlocker(self.position):
                self.position.setRange(0, len(rows) - 1)
                self.position.setValue(ok[len(ok) // 2] if ok else 0)
            self.inspect()
        else:
            if self.curve and not self.curve[0][0] <= self.adc.value() <= self.curve[-1][0]:
                with C.QSignalBlocker(self.adc):
                    self.adc.setValue(self.curve[len(self.curve) // 2][0])
            self.lookup()

    def choose_adc(self, value):
        with C.QSignalBlocker(self.direction):
            self.direction.setCurrentIndex(0)
        self.adc.setValue(value)
        self.lookup()

    def lookup(self, *_args):
        if not self.kind or self.kind == "torch_history" or self.mode.currentIndex():
            return
        reverse = self.direction.currentIndex() == 1
        self.adc.setVisible(not reverse)
        self.kg.setVisible(reverse)
        if reverse:
            pair = nearest_code(self.curve, self.kg.value())
            adc, kg = pair or (None, None)
            text = f"≈ {adc} ADC  ·  {force(kg)}" if pair else "범위 밖"
        else:
            adc = self.adc.value()
            kg = predict(self.result.candidates[self.kind], adc)
            text = force(kg) if kg is not None else "범위 밖"
        self.answer.setText(text)
        self.graph.mark(adc if kg is not None else None, kg)

    def choose_time(self, seconds):
        if self.series:
            self.position.setValue(
                min(range(len(self.series)), key=lambda i: abs(self.series[i]["time"] - seconds))
            )

    def inspect(self, *_args):
        i = self.position.value()
        if self.mode.currentIndex() and self.series:
            p = self.series[i]
            self.timeline.mark_time(p["time"])
            obs = f" · 승인 {p['observed']:.2f}" if p["observed"] is not None else ""
            median = p.get("median", p["adc"])
            value = "—" if median is None else f"{median:g}"
            prediction = force(p["predicted"])
            if p["predicted"] is None:
                if median is None or (self.kind == "torch_history" and i < HISTORY_COUNT - 1):
                    prediction = "표본 부족"
                else:
                    model = self.result.candidates[self.kind]
                    prediction = (
                        "범위 밖" if not model["low"] <= median <= model["high"] else "추정 불가"
                    )
            text = f"{p['time']:.3f}초 · {prediction}{obs}\n입력 ADC {value} · 원본 ADC {p['adc']}"
            self.readout.setToolTip(
                f"시간창 중앙값 {value} ADC  ·  승인 {force(p['observed'])}\n"
                "단조 제약을 켜면 입력 ADC 중앙값이 높아질 때 추정 kgf가 낮아지지 않습니다."
            )
        elif self.points:
            p = self.points[i]
            self.graph.mark(p["adc"], p["predicted"], p["kg"])
            text = f"{p['run_id'][:8]} {p['id']} · ADC {p['adc']:g} · 승인 {p['kg']:.2f} → 추정 {force(p['predicted'])}"
            self.readout.setToolTip("같은 ADC도 직전 15개 표본에 따라 달라집니다.")
        else:
            return
        self.readout.setText(text)

    def enlarge(self):
        if not self.kind:
            return
        dialog = W.QDialog(self)
        dialog.setAttribute(C.Qt.WA_DeleteOnClose)
        dialog.setWindowTitle(f"모델 추정 결과 · {self.result.mid[:8]}")
        dialog.resize(1050, 680)
        view = ModelViewer(self.main, expanded=True)
        body = col(view, row(None, button("닫기", dialog.accept)))
        body.setContentsMargins(15, 15, 15, 15)
        dialog.setLayout(body)
        view.compare.setChecked(self.compare.isChecked())
        view.adc.setValue(self.adc.value())
        view.kg.setValue(self.kg.value())
        view.direction.setCurrentIndex(self.direction.currentIndex())
        view.load(self.result, self.kind, self.run_box.currentData(), self.mode.currentIndex())
        view.position.setValue(self.position.value())
        dialog.open()

    def export(self):
        timeline = self.mode.currentIndex() == 1
        rid = self.run_box.currentData() if timeline else None
        suffix = rid[:8] if rid else "관계"
        target, _ = W.QFileDialog.getSaveFileName(
            self,
            "모델 추정 결과 저장",
            f"{self.result.mid[:8]}-{self.kind}-{suffix}.csv",
            "CSV (*.csv)",
        )
        if target:
            try:
                export_result(
                    Path(target),
                    self.result,
                    self.kind,
                    self.curve,
                    self.points,
                    rid=rid,
                    series=self.series if timeline else None,
                )
                self.main.message(f"모델 추정 결과 저장 · {target}")
            except OSError as exc:
                self.main.message(f"새 파일명을 확인하세요 · {exc}")
