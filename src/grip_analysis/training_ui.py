"""Select reviewed revisions and compare local calibration models."""

from importlib.util import find_spec

from PySide6 import QtCore as C
from PySide6 import QtWidgets as W

from .cross_validation import person_key
from .domain import RUN_NAME_LIMIT, Sync
from .model_results import ModelResult
from .model_viewer import ModelViewer
from .preview import MODEL_NAMES as NAMES
from .protocol import SAMPLE_COUNT
from .run_manager import danger, size_text
from .single_ui import SingleRun, stamp
from .storage import CleanupError, child, read_json
from .training import train
from .widgets import button, col, label, panel, row, run_label, tree

CRITERIA = {"loto": "회차별 MAE", "lopo": "사람별 MAE", "holdout": "기존 독립 시험"}


def errors(score):
    if score["mae"] is None:
        return "자료 부족"
    return f"{score['mae']:.3f} / {score['max']:.3f} kgf   ({score['coverage']:.0%})"


def mae(score):
    if score["mae"] is None:
        return "—"
    return f"{score['mae']:.3f} kgf ({score['coverage']:.0%})"


def prior_people(store):
    """Reuse the last grouping per run without modifying any run metadata."""
    previous = {}
    for path in store.training.glob("*/manifest.json"):
        try:
            info = read_json(path)
            for rid, name in info.get("people", {}).items():
                if isinstance(name, str) and info["created"] > previous.get(rid, ("", ""))[0]:
                    previous[rid] = info["created"], name
        except (AttributeError, KeyError, OSError, TypeError, ValueError):
            continue
    return {rid: name for rid, (_, name) in previous.items()}


class DeleteModelsDialog(W.QDialog):
    def __init__(self, parent, plan, entries):
        super().__init__(parent)
        self.setWindowTitle("학습 모델 삭제 확인")
        self.setMinimumWidth(560)
        self.targets = W.QPlainTextEdit()
        self.targets.setReadOnly(True)
        self.targets.setAccessibleName("삭제할 학습 모델")
        self.targets.setPlainText("\n".join(entries))
        self.targets.setFixedHeight(min(180, 26 * len(entries) + 24))
        info = [
            label(f"예상 확보 공간   {size_text(plan.size_bytes)}", "metric"),
            self.targets,
            label(
                f"후보 모델, 보정표, 평가 결과와 연결된 학습 기록 {plan.training_count}개를 지웁니다."
            ),
        ]
        if plan.active_id in plan.model_ids:
            info.append(label(f"현재 적용 중인 {plan.active_id[:8]} 모델의 적용도 해제됩니다."))
        if plan.previous_id in plan.model_ids:
            info.append(label(f"삭제 후 {plan.previous_id[:8]} 모델로 되돌릴 수 없습니다."))
        if plan.pinned_count:
            note = label(
                f"이 모델로 측정한 {plan.pinned_count}회는 저장된 예상값을 유지합니다. "
                "정렬을 수정하면 삭제한 모델로 예상값을 다시 계산할 수 없습니다."
            )
            note.setWordWrap(True)
            info.append(note)
        self.confirm = danger("영구 삭제", self.accept)
        self.confirm.setObjectName("dangerConfirm")
        self.cancel = button("취소", self.reject)
        self.cancel.setDefault(True)
        layout = col(
            label(f"선택한 학습 모델 {len(plan.model_ids)}개를 삭제할까요?", "heading"),
            panel(*info),
            label("회차, 원본 ADC, 영상과 분석 버전은 유지됩니다."),
            row(label("삭제한 모델은 복구할 수 없습니다."), None, self.cancel, self.confirm),
        )
        layout.setContentsMargins(20, 20, 20, 20)
        self.setLayout(layout)
        self.cancel.setFocus()


class Training(W.QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        self.root = None
        self.choices = tree(["회차", "측정 조건", "분석 버전", "검토 상태", "측정자"])
        self.choices.itemChanged.connect(self.update_selection)
        self.choices.header().setSectionResizeMode(1, W.QHeaderView.Stretch)
        self.choices.header().setStretchLastSection(False)
        self.choices.header().setSectionResizeMode(4, W.QHeaderView.Fixed)
        self.choices.setColumnWidth(4, 180)
        self.criterion = W.QComboBox()
        for key, name in CRITERIA.items():
            self.criterion.addItem(name, key)
        self.criterion.currentIndexChanged.connect(self.update_selection)
        self.selection_note = label()
        self.selection_note.setWordWrap(True)
        self.select_all_runs = button("회차 전체 선택", lambda: self.select_all(True))
        self.select_all_runs.setToolTip(
            "체크 가능한 회차를 모두 선택합니다. 검토가 끝나지 않은 회차는 학습에서 보류됩니다."
        )
        self.select_ready = button("검토 완료만", lambda: self.select_all(True, ready_only=True))
        self.select_ready.setToolTip("정렬과 품질 검토가 끝난 회차만 모두 선택합니다.")
        self.clear_checks = button("선택 해제", lambda: self.select_all(False))
        self.copy_names = button("회차명 채우기", self.fill_names)
        self.copy_names.setToolTip(
            "빈 측정자 칸에 회차 이름을 복사합니다. 같은 사람은 같은 이름으로 맞춰 주세요."
        )
        self.versions = tree(
            [
                "모델",
                "방식",
                "유효 ADC",
                "선택 기준",
                "회차별 MAE",
                "사람별 MAE",
                "독립 시험 평균 / 최대",
                "학습 일시",
            ]
        )
        for col_index in (2, 4, 5, 6):
            self.versions.setColumnHidden(col_index, True)
        self.versions.setMinimumWidth(340)
        self.versions.setMinimumHeight(90)
        self.versions.setSelectionMode(W.QAbstractItemView.ExtendedSelection)
        self.versions.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        self.versions.itemSelectionChanged.connect(self.describe)
        self.versions.itemDoubleClicked.connect(self.expand_selection)
        self.details_button = button("교차검증 상세", self.details)
        self.delete_button = danger("선택 모델 삭제", self.delete_models)
        self.delete_button.setToolTip(
            "⌘ 또는 Ctrl을 누른 채 클릭하거나 Shift로 범위를 선택해 여러 모델을 지울 수 있습니다."
        )
        self.apply_button = button("채택 모델 적용", self.activate, True)
        self.apply_button.setToolTip(
            "그래프에서 ‘채택’으로 표시된 방식을 선택하면 적용할 수 있습니다."
        )
        self.ml = W.QCheckBox("PyTorch 포함")
        self.ml.setEnabled(find_spec("torch") is not None)
        self.ml.setToolTip(
            "기본 후보인 로그 회귀, 단조 회귀, 구간 선형에 신경망을 추가합니다."
            if self.ml.isEnabled()
            else "현재 환경에 PyTorch가 없습니다."
        )
        self.history = W.QCheckBox("시계열 0.3초")
        self.history.setToolTip(
            "PyTorch 비교에 현재 ADC 중앙값과 직전 표본 15개를 쓰는 신경망을 추가합니다. 15개가 없는 지점은 모든 후보에서 제외합니다."
        )
        self.history.setEnabled(self.ml.isEnabled())
        self.monotone = W.QCheckBox("ADC 단조 제약")
        self.monotone.setChecked(True)
        self.monotone.hide()
        self.monotone.setToolTip(
            "입력 ADC 중앙값이 커지면 직전 신호가 달라도 추정 kgf가 낮아지지 않도록 모든 후보를 제한합니다. "
            "같은 ADC에서 이력의 영향은 작아지며, 검증 오차는 커질 수 있습니다. 해제하면 기존 방식으로 학습합니다."
        )
        self.history.toggled.connect(self.toggle_history)
        self.ml.toggled.connect(self.toggle_ml)
        self.active = label()
        self.notes = label()
        self.notes.setWordWrap(True)
        self.viewer = ModelViewer(main)
        self.viewer.method.currentIndexChanged.connect(self.update_apply)
        self.adc = self.viewer.adc
        self.answer = self.viewer.answer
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
        self.learn_button = button("일괄 학습", self.learn, True)
        selection_status = row(self.selection_note, self.monotone)
        selection_status.setStretch(0, 1)
        self.selection_panel = panel(
            row(
                label("학습 회차", "metric"),
                self.select_all_runs,
                self.select_ready,
                self.clear_checks,
                self.copy_names,
                None,
                label("선택 기준"),
                self.criterion,
                self.ml,
                self.history,
                self.learn_button,
            ),
            self.choices,
            selection_status,
            padding=10,
        )
        self.choices.setMinimumHeight(86)
        versions = panel(
            row(label("저장 모델", "metric"), None, self.details_button, self.delete_button),
            self.versions,
            self.notes,
            row(
                button("적용 해제", lambda: self.apply(None)),
                button("되돌리기", self.undo),
                None,
                self.apply_button,
            ),
            padding=10,
        )
        versions.setMinimumWidth(370)
        self.results_split = W.QSplitter(C.Qt.Horizontal)
        self.results_split.setChildrenCollapsible(False)
        self.results_split.addWidget(versions)
        self.results_split.addWidget(panel(self.viewer, padding=10))
        self.results_split.setSizes([398, 810])
        self.results_split.setStretchFactor(0, 0)
        self.results_split.setStretchFactor(1, 1)
        layout = W.QSplitter(C.Qt.Vertical)
        layout.setChildrenCollapsible(False)
        layout.addWidget(self.selection_panel)
        layout.addWidget(self.results_split)
        layout.setSizes([218, 410])
        layout.setStretchFactor(0, 1)
        layout.setStretchFactor(1, 2)
        batch.setLayout(col(layout))

    def toggle_history(self, checked):
        self.monotone.setVisible(checked)
        if checked:
            self.ml.setChecked(True)
        self.update_selection()

    def toggle_ml(self, checked):
        if not checked:
            self.history.setChecked(False)

    def expand_selection(self):
        if self.selected():
            self.viewer.enlarge()

    def items(self):
        for i in range(self.choices.topLevelItemCount()):
            item = self.choices.topLevelItem(i)
            if not item.isDisabled():
                yield item, item.data(0, C.Qt.UserRole), self.choices.itemWidget(item, 4)

    def select_all(self, checked, *, ready_only=False):
        with C.QSignalBlocker(self.choices):
            for item, _, _ in self.items():
                ready = item.data(3, C.Qt.UserRole)
                select = checked and (ready or not ready_only)
                item.setCheckState(0, C.Qt.Checked if select else C.Qt.Unchecked)
        self.update_selection()

    def fill_names(self):
        for item, _, editor in self.items():
            if not editor.text().strip():
                editor.setText(item.data(4, C.Qt.UserRole))

    def update_selection(self):
        selected = [
            (item, editor) for item, _, editor in self.items() if item.checkState(0) == C.Qt.Checked
        ]
        people = [
            person_key(editor.text()) for item, editor in selected if item.data(3, C.Qt.UserRole)
        ]
        prefix = f"선택 {len(selected)}회   ·   검토 완료 {len(people)}회"
        if len(people) < len(selected):
            prefix += f"   ·   검토 필요 {len(selected) - len(people)}회 보류"
        criterion = self.criterion.currentData()
        can_group = "" not in people and len(set(people)) >= 2
        if len(people) < 2:
            note = "같은 조건의 검토 완료 회차를 2개 이상 선택하세요. 같은 사람은 측정자 칸에 같은 이름을 입력하세요."
        elif criterion == "holdout":
            note = (
                "회차 ID 순서로 마지막 1회 시험, 직전 1회 검증, 나머지 학습  ·  교차검증 생략"
                if len(people) > 2
                else "2회는 별도 검증 자료가 부족해 단조 회귀를 사용합니다."
            )
        elif criterion == "lopo" and not can_group:
            note = "사람별 MAE를 기준으로 삼으려면 모든 측정자를 입력하세요. 서로 다른 측정자가 2명 이상 필요합니다."
        elif "" in people:
            note = f"측정자 미입력 {people.count('')}회  ·  사람별 검증은 모든 측정자를 입력하면 함께 계산합니다."
        elif len(set(people)) < 2:
            note = "측정자 1명  ·  사람별 검증은 2명 이상 필요합니다."
        else:
            note = f"측정자 {len(set(people))}명  ·  회차별 + 사람별 교차검증  ·  같은 사람의 이름이 모두 같은지 확인하세요."
        if self.history.isChecked():
            prefix += "   ·   직전 15개 표본 사용"
        self.selection_note.setText(prefix + "   /   " + note)
        self.learn_button.setEnabled(len(people) >= 2 and (criterion != "lopo" or can_group))

    def refresh(self):
        store = self.main.store
        previous = prior_people(store)
        checked = {}
        if self.root == store.root:
            for item, rid, editor in self.items():
                previous[rid] = editor.text()
                if item.checkState(0) == C.Qt.Checked:
                    checked[rid] = self.choices.itemWidget(item, 2).currentText()
        self.root = store.root
        runs = store.list_runs()
        with C.QSignalBlocker(self.choices):
            self.choices.clear()
            for run in runs:
                self.add_run(run, previous.get(run.run_id, ""), checked.get(run.run_id))
        self.update_selection()
        self.refresh_models()
        self.single.refresh(runs)
        index = int(self.main.run is None and self.single.source.count() > 1)
        self.pages.setCurrentIndex(index)
        self.modes.button(index).setChecked(True)

    def add_run(self, run, person, checked):
        c = run.conditions
        desc = f"{c.sensor} / {c.resistance} / {c.voltage} / {c.mount}" if c else "영상 단독"
        revs = self.main.store.revisions(run.run_id)
        state = (
            f"보류 · {run.count:,}개 기록" if run.complete and run.count != SAMPLE_COUNT else "보류"
        )
        item = W.QTreeWidgetItem([run_label(run), desc, "", state, ""])
        item.setToolTip(0, f"{run.run_id}\n{run.name}".strip())
        item.setToolTip(1, desc)
        item.setData(0, C.Qt.UserRole, run.run_id)
        item.setData(4, C.Qt.UserRole, run.name)
        self.choices.addTopLevelItem(item)
        combo = W.QComboBox()
        combo.addItems(list(reversed(revs)))
        self.choices.setItemWidget(item, 2, combo)
        if not run.training_candidate or not revs:
            item.setDisabled(True)
            combo.setEnabled(False)
            return
        editor = W.QLineEdit(person)
        editor.setMaxLength(RUN_NAME_LIMIT)
        editor.setPlaceholderText("사람별 검증용")
        editor.setAccessibleName(f"{run_label(run)} 측정자")
        editor.setToolTip(
            "같은 측정자는 같은 이름이나 코드로 묶습니다. 회차 이름은 바뀌지 않습니다."
        )
        editor.textChanged.connect(self.update_selection)
        self.choices.setItemWidget(item, 4, editor)
        item.setCheckState(0, C.Qt.Checked if checked in revs else C.Qt.Unchecked)
        if checked in revs:
            combo.setCurrentText(checked)
        combo.currentTextChanged.connect(lambda rev: self.show_state(item, run, rev))
        self.show_state(item, run, combo.currentText())

    def show_state(self, item, run, rev):
        path = self.main.store.folder(run.run_id) / "analysis" / rev / "sync.json"
        sync = Sync(**read_json(path))
        ready = bool(sync.confirmed and sync.aligned(run) and sync.video)
        state = "검토 완료" if ready else "검토 필요"
        lag = "0 ms 가정" if sync.lag_ms is None else f"{sync.lag_ms:g} ms"
        item.setData(3, C.Qt.UserRole, ready)
        item.setText(3, f"{state} · {lag}")

    def refresh_models(self, selected_mid=None):
        store = self.main.store
        active = store.active()["model_id"]
        self.active.setText(f"활성 모델    {active[:8] if active else '없음'}")
        with C.QSignalBlocker(self.versions):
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
                cv = scores.get("cross_validation")
                winner = model["kind"]
                item = W.QTreeWidgetItem(
                    [
                        mid[:8],
                        NAMES[winner],
                        f"{model['low']:g} ~ {model['high']:g}",
                        CRITERIA[scores["criterion"]] if cv else scores["status"],
                        mae(cv["loto"]["scores"][winner]) if cv else "—",
                        mae(cv["lopo"]["scores"][winner]) if cv else "—",
                        "—" if cv else errors(scores["test"]),
                        stamp(snapshot["created"]),
                    ]
                )
                item.setData(0, C.Qt.UserRole, mid)
                item.setToolTip(0, f"{snapshot['created']}\n{mid}")
                snapshots.append((snapshot["created"], item))
            except (OSError, ValueError, TypeError, KeyError):
                self.main.message(f"모델 {path.parent.name[:8]}의 저장 파일을 확인하세요.")
        for _, item in sorted(snapshots, key=lambda row: row[0], reverse=True):
            self.versions.addTopLevelItem(item)
        if snapshots:
            target = next(
                (item for _, item in snapshots if item.data(0, C.Qt.UserRole) == selected_mid),
                self.versions.topLevelItem(0),
            )
            with C.QSignalBlocker(self.versions):
                self.versions.setCurrentItem(target)
        self.describe()

    def selected(self):
        items = self.versions.selectedItems()
        return items[0].data(0, C.Qt.UserRole) if len(items) == 1 else None

    def update_apply(self):
        result = self.viewer.result
        self.apply_button.setEnabled(
            result is not None
            and self.viewer.kind == result.winner
            and self.selected() == result.mid
        )

    def describe(self):
        count = len(self.versions.selectedItems())
        self.delete_button.setEnabled(count > 0)
        self.delete_button.setText(f"모델 {count}개 삭제" if count > 1 else "선택 모델 삭제")
        self.apply_button.setEnabled(False)
        self.adc.setEnabled(count == 1)
        self.details_button.setEnabled(False)
        if count != 1:
            self.viewer.load(None)
        if count > 1:
            self.notes.setText(f"모델 {count}개 선택  ·  상세 조회나 적용은 한 모델만 선택하세요.")
            self.answer.setText("—")
            return
        self.notes.setText(
            "로그 회귀, 단조 회귀, 구간 선형을 같은 데이터에서 비교합니다. 표시 지연 미확정 시 0 ms로 계산합니다."
        )
        if mid := self.selected():
            store = self.main.store
            snap = store.model(mid)
            scores = read_json(store.models / mid / "metrics.json")
            parts = [" / ".join(snap["conditions"].values())]
            if "runs" in scores:
                parts.append(
                    f"사용 {scores['runs']}회   ·   지연 0 ms 가정 {len(scores['assumed_zero_lag'])}회"
                )
            if snap["settings"].get("history_length"):
                constraint = "단조 제약 켬" if snap["settings"].get("monotone") else "단조 제약 끔"
                parts.append(
                    f"시계열 포함 · {constraint} · 이력 부족 {scores.get('history_excluded', 0)}점 제외"
                )
            if cv := scores.get("cross_validation"):
                self.details_button.setEnabled(True)
                key = scores["criterion"]
                if reason := cv["lopo"]["reason"]:
                    parts.append(f"사람별 검증 보류 · {reason}")
                failed = set(scores["fit_failures"])
                for fold in cv[key]["folds"]:
                    failed.update(fold["failures"])
                parts.append(
                    CRITERIA[key]
                    + " (kgf)   "
                    + "   /   ".join(
                        NAMES[k]
                        + " "
                        + (f"{v['mae']:.3f}" if k not in failed and v["mae"] is not None else "—")
                        for k, v in cv[key]["scores"].items()
                    )
                )
            else:
                parts.append(
                    scores["status"] + "   ·   시험 평균 / 최대   " + errors(scores["test"])
                )
                parts.append(
                    "검증 MAE (kgf)  "
                    + "  /  ".join(
                        NAMES[k] + " " + (f"{v['mae']:.3f}" if v["mae"] is not None else "—")
                        for k, v in scores["validation"].items()
                    )
                )
            self.notes.setText("\n".join(parts))
            try:
                self.viewer.load(ModelResult(store, snap, scores))
                self.update_apply()
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                self.viewer.load(None)
                self.viewer.unavailable("저장된 모델과 학습 기록을 확인하세요.")

    def details(self):
        if self.details_button.isEnabled() and (mid := self.selected()):
            from .validation_ui import ValidationDialog

            store = self.main.store
            folder = store.models / mid
            try:
                tid = store.model(mid)["training_id"]
                manifest = read_json(child(store.training, tid) / "manifest.json")
                metrics = read_json(folder / "metrics.json")
                candidates = read_json(folder / "candidates.json")
                dialog = ValidationDialog(self, metrics, manifest, candidates)
                dialog.open()
            except (OSError, ValueError, KeyError, TypeError):
                self.main.message(
                    "교차검증 기록을 열 수 없습니다. 학습 기록과 모델 파일을 확인하세요."
                )

    def learn(self):
        selected, people = [], {}
        for item, rid, editor in self.items():
            if item.checkState(0) == C.Qt.Checked:
                selected.append((rid, self.choices.itemWidget(item, 2).currentText()))
                people[rid] = editor.text()
        ml = self.ml.isChecked()
        history = self.history.isChecked()
        monotone = history and self.monotone.isChecked()
        criterion = self.criterion.currentData()
        self.main.busy(
            "회차 원본 확인 중",
            lambda emit, stop: train(
                self.main.store,
                selected,
                ml,
                history=history,
                monotone=monotone,
                people=people,
                criterion=criterion,
                progress=emit,
                stop=stop,
            ),
            self.finished,
            lambda step, detail: self.main.message(f"{step}   ·   {detail}"),
        )

    def finished(self, mid):
        self.refresh_models(mid)
        self.single.refresh(self.main.store.list_runs())
        tid = self.main.store.model(mid)["training_id"]
        info = read_json(self.main.store.training / tid / "manifest.json")
        self.main.message(
            f"모델 {mid[:8]} 저장 · {len(info['groups'])}회 사용, {len(info['skipped'])}회 보류 · 적용 전"
        )

    def activate(self):
        if self.apply_button.isEnabled() and (mid := self.selected()):
            self.apply(mid)

    def delete_models(self):
        items = self.versions.selectedItems()
        if not items:
            return
        store = self.main.store
        try:
            ids = tuple(item.data(0, C.Qt.UserRole) for item in items)
            plan = store.model_deletion_plan(ids)
            entries = ["  ·  ".join(item.text(i) for i in (0, 1, 3, 7)) for item in items]
            dialog = DeleteModelsDialog(self, plan, entries)
            try:
                if dialog.exec() != W.QDialog.Accepted:
                    return
            finally:
                dialog.deleteLater()
            store.delete_models(plan)
            result = f"학습 모델 {len(ids)}개 삭제 완료 · {size_text(plan.size_bytes)}"
        except CleanupError as exc:
            result = str(exc)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.main.message(f"모델 삭제 실패 · {exc}")
            return
        self.refresh_models()
        self.single.refresh(store.list_runs())
        self.main.message(result)

    def undo(self):
        self.main.store.rollback()
        self.refresh_models()
        self.single.refresh(self.main.store.list_runs())

    def apply(self, mid):
        self.main.store.activate(mid)
        self.refresh_models(mid or self.selected())
        self.single.refresh(self.main.store.list_runs())
        self.main.message("이후 같은 조건으로 시작하는 회차부터 적용됩니다.")
