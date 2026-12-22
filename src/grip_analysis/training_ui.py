from importlib.util import find_spec

from PySide6 import QtCore as C
from PySide6 import QtWidgets as W

from .preview import predict
from .protocol import ADC_MAX, SAMPLE_COUNT
from .single_ui import SingleRun
from .storage import read_json
from .training import train
from .widgets import button, col, label, panel, row, spin, tree

NAMES = {"linear": "구간 선형", "isotonic": "단조 회귀", "torch": "PyTorch"}


def errors(score):
    if score["mae"] is None:
        return "자료 부족"
    return f"{score['mae']:.3f} / {score['max']:.3f} kg   ({score['coverage']:.0%})"


class Training(W.QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        self.choices = tree(["회차", "측정 조건", "분석 버전", "상태"])
        self.versions = tree(["모델", "방식", "유효 ADC", "시험 평균 / 최대 (비율)"])
        self.versions.itemSelectionChanged.connect(self.describe)
        self.ml = W.QCheckBox("PyTorch 포함")
        self.ml.setEnabled(find_spec("torch") is not None)
        self.active = label()
        self.notes = label()
        self.notes.setWordWrap(True)
        self.adc = spin(0, ADC_MAX, 1)
        self.adc.setValue(642)
        self.adc.valueChanged.connect(self.lookup)
        self.answer = label("—", "metric")
        self.single = SingleRun(main)
        self.pages = W.QStackedWidget()
        self.pages.addWidget(self.single)
        batch = W.QWidget()
        self.pages.addWidget(batch)
        self.single_button = W.QPushButton("한 회차 분석")
        self.batch_button = W.QPushButton("일괄 학습 · 모델 관리")
        self.modes = W.QButtonGroup(self)
        for i, control in enumerate((self.single_button, self.batch_button)):
            control.setCheckable(True)
            control.setStyleSheet(
                "QPushButton:checked {color:white; background:#03796b; border-color:#03796b;}"
            )
            self.modes.addButton(control, i)
        self.modes.idClicked.connect(self.pages.setCurrentIndex)
        self.single_button.setChecked(True)
        self.setLayout(
            col(
                row(
                    label("보정표", "heading"),
                    self.single_button,
                    self.batch_button,
                    None,
                    self.active,
                ),
                self.pages,
            )
        )
        batch.setLayout(
            col(
                panel(
                    row(
                        label("학습 회차", "metric"),
                        None,
                        self.ml,
                        button("일괄 학습", self.learn, True),
                    ),
                    self.choices,
                ),
                panel(
                    row(
                        label("모델 비교", "metric"),
                        None,
                        button("적용 해제", lambda: self.apply(None)),
                        button("되돌리기", self.undo),
                        button("선택 모델 적용", self.activate, True),
                    ),
                    self.versions,
                    self.notes,
                    row(label("선택 모델 조회  ·  ADC"), self.adc, self.answer, None),
                ),
            )
        )

    def refresh(self):
        store = self.main.store
        self.choices.clear()
        runs = store.list_runs()
        for run in runs:
            c = run.conditions
            desc = f"{c.sensor} / {c.resistance} / {c.voltage} / {c.mount}" if c else "영상 단독"
            revs = store.revisions(run.run_id)
            available = run.training_candidate and revs
            state = "승인 확인 필요" if available else "보류"
            if run.complete and run.count != SAMPLE_COUNT:
                state = f"보류 · {run.count:,}개 기록"
            if available:
                meta = store.folder(run.run_id) / "analysis" / revs[-1] / "sync.json"
                if read_json(meta)["confirmed"]:
                    state = "검토 완료"
            item = W.QTreeWidgetItem([run.run_id[:8], desc, "", state])
            item.setData(0, C.Qt.UserRole, run.run_id)
            self.choices.addTopLevelItem(item)
            combo = W.QComboBox()
            combo.addItems(list(reversed(revs)))
            self.choices.setItemWidget(item, 2, combo)
            if available:
                item.setCheckState(0, C.Qt.Unchecked)
                combo.currentTextChanged.connect(
                    lambda rev, row=item, rid=run.run_id: self.show_state(row, rid, rev)
                )
            else:
                item.setDisabled(True)
        self.refresh_models()
        self.single.refresh(runs)
        # Open on the current measurement. Keep the multi-run workflow for
        # sessions opened directly into a collection without a selected run.
        index = int(self.main.run is None and self.single.source.count() > 1)
        self.pages.setCurrentIndex(index)
        self.modes.button(index).setChecked(True)

    def show_state(self, row, rid, rev):
        path = self.main.store.folder(rid) / "analysis" / rev / "sync.json"
        row.setText(3, "검토 완료" if read_json(path)["confirmed"] else "승인 확인 필요")

    def refresh_models(self):
        store = self.main.store
        active = store.active()["model_id"]
        self.active.setText(f"활성 모델    {active[:8] if active else '없음'}")
        self.versions.clear()
        snapshots = []
        for path in store.models.glob("*/model.json"):
            if path.parent.name.startswith("."):
                continue
            try:
                mid = path.parent.name
                snapshot = store.model(mid)
                if snapshot["model_id"] != mid:
                    continue
                model = snapshot["model"]
                scores = read_json(path.with_name("metrics.json"))
                item = W.QTreeWidgetItem(
                    [
                        mid[:8],
                        NAMES[model["kind"]],
                        f"{model['low']} ~ {model['high']}",
                        errors(scores["test"]),
                    ]
                )
                item.setData(0, C.Qt.UserRole, mid)
                snapshots.append((snapshot["created"], item))
            except (OSError, ValueError, TypeError, KeyError):
                # A missing batch artifact should not block inspection of another run.
                self.main.message(f"모델 {path.parent.name[:8]}의 저장 파일을 확인하세요.")
        for _, item in sorted(snapshots, key=lambda row: row[0], reverse=True):
            self.versions.addTopLevelItem(item)
        if snapshots:
            self.versions.setCurrentItem(self.versions.topLevelItem(0))
        self.describe()

    def selected(self):
        item = self.versions.currentItem()
        return item.data(0, C.Qt.UserRole) if item else None

    def describe(self):
        self.notes.setText("저장된 분석 버전을 선택한 후 일괄 학습을 실행하세요.")
        if mid := self.selected():
            store = self.main.store
            snap = store.model(mid)
            scores = read_json(store.models / mid / "metrics.json")
            comparison = "    ".join(
                NAMES[k] + "  " + errors(v) for k, v in scores["validation"].items()
            )
            self.notes.setText(
                " / ".join(snap["conditions"].values())
                + "   ·   "
                + scores["status"]
                + "\n검증 평균 / 최대 (평가 비율)    "
                + comparison
            )
        self.lookup()

    def lookup(self):
        mid = self.selected()
        kg = predict(self.main.store.model(mid)["model"], self.adc.value()) if mid else None
        self.answer.setText(f"{kg:.2f} kg" if kg is not None else "범위 밖" if mid else "모델 없음")

    def learn(self):
        selected = []
        for i in range(self.choices.topLevelItemCount()):
            item = self.choices.topLevelItem(i)
            if item.checkState(0) == C.Qt.Checked:
                selected.append(
                    (item.data(0, C.Qt.UserRole), self.choices.itemWidget(item, 2).currentText())
                )
        ml = self.ml.isChecked()
        self.main.busy(
            "일괄 학습 중",
            lambda *_: train(self.main.store, selected, ml),
            self.finished,
            cancellable=False,
        )

    def finished(self, mid):
        self.refresh_models()
        self.single.refresh(self.main.store.list_runs())
        tid = self.main.store.model(mid)["training_id"]
        info = read_json(self.main.store.training / tid / "manifest.json")
        self.main.message(
            f"모델 {mid[:8]} 저장 · {len(info['groups'])}회 사용, {len(info['skipped'])}회 보류 · 적용 전"
        )

    def activate(self):
        if mid := self.selected():
            self.apply(mid)

    def undo(self):
        self.main.store.rollback()
        self.refresh_models()
        self.single.refresh(self.main.store.list_runs())

    def apply(self, mid):
        self.main.store.activate(mid)
        self.refresh_models()
        self.single.refresh(self.main.store.list_runs())
        self.main.message("이후 같은 조건으로 시작하는 회차부터 적용됩니다.")
