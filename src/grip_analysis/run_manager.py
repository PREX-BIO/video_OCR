"""Browse recordings and explicitly delete one recording or selected analysis snapshots."""

from datetime import datetime
from pathlib import Path

from PySide6 import QtCore as C
from PySide6 import QtWidgets as W

from .storage import CleanupError, path_size, read_json
from .widgets import button, col, label, panel, row, tree


def status(run):
    if run.synthetic:
        return "합성 데이터"
    return {
        "complete": "측정 완료 · 영상 미연결" if not run.video else "측정 완료 · 영상 연결",
        "review": "보드 지연 검토",
        "incomplete": "불완전 · 읽기 전용",
        "video_only": "영상 단독",
    }.get(run.status, run.status)


def size_text(size):
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1000:
            return f"{size:g} B" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1000
    return f"{size:.1f} TB"


def local_date(run):
    try:
        return datetime.fromisoformat(run.created).astimezone().strftime("%Y.%m.%d  %H:%M")
    except ValueError:
        return run.created[:16]


def danger(text, slot):
    control = button(text, slot)
    control.setObjectName("danger")
    control.setAutoDefault(False)
    return control


class DeleteDialog(W.QDialog):
    """Cancellation is the default, even when a destructive action has keyboard focus."""

    def __init__(self, parent, run, plan, total, unsaved):
        super().__init__(parent)
        self.setWindowTitle("영구 삭제 확인")
        self.setFixedWidth(535)
        whole = plan.revisions is None
        subject = "회차 전체" if whole else f"분석 버전 {len(plan.revisions)}개"
        title = label(f"{subject}를 영구 삭제할까요?", "heading")
        contents = [
            label(f"{local_date(run)}    ·    {run.run_id[:8]}", "readout"),
            label(f"예상 확보 공간   {size_text(plan.size_bytes)}", "metric"),
        ]
        if whole:
            summary = f"분석 버전 {total}개"
            if run.status != "video_only":
                summary = f"ADC 표본 {run.count:,}개와 " + summary
            contents.append(label(f"{summary}를 포함해 회차 폴더 전체가 삭제됩니다."))
        else:
            versions = W.QPlainTextEdit("   ·   ".join(plan.revisions))
            versions.setReadOnly(True)
            versions.setFixedHeight(42 if len(plan.revisions) <= 4 else 68)
            versions.setStyleSheet("background:#f0f5f8;border:0;border-radius:5px;padding:4px;")
            contents.append(versions)
            remaining = total - len(plan.revisions)
            keep = "ADC 원본은" if run.status != "video_only" else "영상 연결 정보는"
            contents.append(
                label(f"{keep} 유지됩니다. 삭제 후 남는 분석 버전은 {remaining}개입니다.")
            )
        if plan.clip_count:
            kind = "이 회차의" if whole else "남은 버전에서 쓰지 않는"
            contents.append(label(f"{kind} 보관용 영상 {plan.clip_count}개도 삭제됩니다."))
        warning = label("삭제 후 복구할 수 없습니다.")
        warning.setStyleSheet("color:#a32d33;font-weight:700;")
        self.confirm = danger("영구 삭제", self.accept)
        self.confirm.setObjectName("dangerConfirm")
        self.cancel = button("취소", self.reject)
        self.cancel.setDefault(True)
        self.discard = W.QCheckBox("저장하지 않은 현재 편집과 영상 설정도 버립니다.")
        self.discard.setVisible(unsaved)
        self.confirm.setEnabled(not unsaved)
        self.discard.toggled.connect(self.confirm.setEnabled)
        layout = col(
            title,
            panel(*contents),
            label("외부 원본 영상, 학습 기록, 보정 모델과 회차 폴더 밖의 결과는 유지됩니다."),
            self.discard,
            row(warning, None, self.cancel, self.confirm),
        )
        layout.setContentsMargins(20, 20, 20, 20)
        self.setLayout(layout)
        self.cancel.setFocus()


class RunManager(W.QDialog):
    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.store = main.store
        self.changed = set()
        self.current_removed = False
        self.requested = None
        self.setWindowTitle("회차 열기 · 관리")
        self.resize(1020, 570)
        self.setMinimumSize(880, 455)
        self.total = label()
        self.runs = tree(["기록 일시", "회차 ID", "분석", "용량"])
        self.versions = tree(["삭제", "버전", "저장 일시", "상태", "용량"])
        for view, title in ((self.runs, "저장한 회차"), (self.versions, "분석 버전")):
            view.setAccessibleName(title)
            view.setAlternatingRowColors(True)
            view.setSelectionMode(W.QAbstractItemView.SingleSelection)
            view.setUniformRowHeights(True)
            view.header().setStretchLastSection(False)
            view.header().setSectionResizeMode(0 if view is self.runs else 3, W.QHeaderView.Stretch)
        self.details = label()
        self.details.setWordWrap(True)
        self.details.setMinimumHeight(50)
        self.run_title = label("회차", "metric")
        self.run_title.setMinimumHeight(30)
        self.version_title = label("분석 버전", "metric")
        self.select_old = button("최신 제외 선택", lambda: self.mark(True))
        self.clear_checks = button("선택 해제", lambda: self.mark(False))
        self.select_old.setToolTip("가장 최근에 저장한 버전 하나를 남기고 나머지를 체크합니다.")
        self.selection = label()
        self.remove_run = danger("회차 전체 삭제", lambda: self.remove(True))
        self.remove_versions = danger("선택 버전 삭제", lambda: self.remove(False))
        self.notice = label()
        self.notice.setWordWrap(True)
        self.close_button = button("닫기", self.reject)
        self.open_button = button("열기", self.open_selected, True)
        self.open_button.setDefault(True)
        self.open_button.setMinimumWidth(116)
        left = panel(
            row(self.run_title, None),
            self.runs,
            self.details,
            row(self.remove_run, None),
            padding=14,
        )
        left.layout().setStretch(1, 1)
        right = panel(
            row(self.version_title, None, self.select_old, self.clear_checks),
            self.versions,
            row(self.selection, None, self.remove_versions),
            padding=14,
        )
        right.layout().setStretch(1, 1)
        panels = row(left, right)
        panels.setStretch(0, 43)
        panels.setStretch(1, 57)
        footer = row(self.notice, self.close_button, self.open_button)
        footer.setStretch(0, 1)
        layout = col(row(label("회차 열기 · 관리", "heading"), None, self.total), panels, footer)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setStretch(1, 1)
        self.setLayout(layout)
        self.runs.currentItemChanged.connect(self.show_versions)
        self.runs.itemDoubleClicked.connect(self.open_selected)
        self.versions.itemDoubleClicked.connect(lambda _, c: self.open_selected() if c else None)
        self.versions.itemChanged.connect(self.update_selection)
        self.versions.currentItemChanged.connect(self.update_open)
        self.reload(main.run.run_id if main.run else None)
        self.notice.setText(
            "행을 선택해 열거나, 삭제할 버전의 체크박스를 선택하세요."
            if self.records
            else "저장된 회차가 없습니다."
        )

    def reload(self, preferred=None):
        self.records = {run.run_id: run for run in self.store.list_runs()}
        current = self.main.run if not self.current_removed else None
        total = 0
        chosen = None
        with C.QSignalBlocker(self.runs):
            self.runs.clear()
            for rid, run in self.records.items():
                size = path_size(self.store.folder(rid))
                total += size
                opened = current and current.run_id == rid
                item = W.QTreeWidgetItem(
                    [
                        local_date(run) + ("  · 열림" if opened else ""),
                        rid[:8],
                        str(len(self.store.revisions(rid))),
                        size_text(size),
                    ]
                )
                item.setData(0, C.Qt.UserRole, rid)
                item.setToolTip(0, f"{rid}\n{status(run)}")
                self.runs.addTopLevelItem(item)
                if preferred == rid:
                    chosen = item
            self.runs.setCurrentItem(chosen or self.runs.topLevelItem(0))
        self.total.setText(f"회차 폴더 사용량   {size_text(total)}")
        self.total.setToolTip(str(self.store.runs))
        self.run_title.setText(f"회차 {len(self.records)}개")
        self.show_versions()

    def show_versions(self):
        item = self.runs.currentItem()
        self.run = self.records[item.data(0, C.Qt.UserRole)] if item else None
        run = self.run
        self.remove_run.setEnabled(bool(run))
        self.details.clear()
        self.details.setToolTip("")
        names = self.store.revisions(run.run_id)[::-1] if run else []
        self.version_title.setText(f"분석 버전 {len(names)}개")
        self.select_old.setEnabled(len(names) > 1)
        with C.QSignalBlocker(self.versions):
            self.versions.clear()
            if run:
                self.populate_versions(run, names)
        self.update_selection()
        self.update_open()

    def populate_versions(self, run, names):
        c = run.conditions
        info = f"{c.sensor}  ·  {c.resistance}  ·  {c.voltage}  ·  {c.mount}" if c else ""
        video = Path(run.video).name if run.video else ""
        self.details.setText("\n".join(filter(None, (status(run), info, video))))
        self.details.setToolTip(f"{run.run_id}\n{info}\n{run.video or ''}")
        active = self.main.run
        opened = (
            self.main.revision
            if active and active.run_id == run.run_id and not self.current_removed
            else None
        )
        preferred = None
        for i, name in enumerate(names):
            path = self.store.folder(run.run_id) / "analysis" / name
            sync = path / "sync.json"
            state = []
            if name == opened:
                state.append("열림")
            if i == 0:
                state.append("최신")
            try:
                timestamp = datetime.fromtimestamp(sync.stat().st_mtime).strftime("%m.%d  %H:%M")
                if read_json(sync).get("confirmed"):
                    state.append("검토 완료")
                byte_count = path_size(path)
                size = size_text(byte_count)
            except (OSError, ValueError, AttributeError):
                byte_count = 0
                timestamp = size = "—"
                state.append("확인 필요")
            item = W.QTreeWidgetItem(["", name, timestamp, " · ".join(state) or "—", size])
            item.setCheckState(0, C.Qt.Unchecked)
            item.setData(4, C.Qt.UserRole, byte_count)
            item.setToolTip(4, "여러 버전이 공유하는 영상은 버전별 용량에서 제외합니다.")
            self.versions.addTopLevelItem(item)
            if name == opened:
                preferred = item
        self.versions.setCurrentItem(preferred or self.versions.topLevelItem(0))

    def mark(self, old):
        with C.QSignalBlocker(self.versions):
            for i in range(self.versions.topLevelItemCount()):
                self.versions.topLevelItem(i).setCheckState(
                    0, C.Qt.Checked if old and i else C.Qt.Unchecked
                )
        self.update_selection()

    def selected_versions(self):
        rows = (self.versions.topLevelItem(i) for i in range(self.versions.topLevelItemCount()))
        return [item.text(1) for item in rows if item.checkState(0) == C.Qt.Checked]

    def update_selection(self):
        count = len(self.selected_versions())
        self.clear_checks.setEnabled(bool(count))
        self.remove_versions.setEnabled(bool(count))
        if count:
            rows = (self.versions.topLevelItem(i) for i in range(self.versions.topLevelItemCount()))
            size = sum(
                item.data(4, C.Qt.UserRole) for item in rows if item.checkState(0) == C.Qt.Checked
            )
            self.selection.setText(f"선택 {count}개    ·    분석 파일 {size_text(size)}")
        else:
            self.selection.setText(
                "체크한 버전만 삭제됩니다."
                if self.versions.topLevelItemCount()
                else "저장된 분석 버전이 없습니다."
            )

    def update_open(self):
        item = self.versions.currentItem()
        self.open_button.setEnabled(bool(self.run))
        self.open_button.setText(f"{item.text(1)} 열기" if item else "회차 열기")

    def open_selected(self):
        if self.run:
            item = self.versions.currentItem()
            self.requested = (self.run.run_id, item.text(1) if item else None)
            self.accept()

    def remove(self, whole):
        if not self.run or self.main.worker or self.main.capture.deadline is not None:
            return
        rid = self.run.run_id
        selected = None if whole else self.selected_versions()
        active = self.main.run
        affects_open = bool(
            active
            and not self.current_removed
            and active.run_id == rid
            and (whole or self.main.revision in selected)
        )
        unsaved = affects_open and (self.main.dirty or self.main.video.draft is not None)
        try:
            plan = self.store.deletion_plan(rid, selected)
            confirm = DeleteDialog(self, self.run, plan, self.versions.topLevelItemCount(), unsaved)
            if not confirm.exec():
                return
            try:
                self.store.delete(plan)
                result = (
                    "회차를 삭제했습니다."
                    if whole
                    else f"분석 버전 {len(selected)}개를 삭제했습니다."
                )
            except CleanupError as exc:
                result = str(exc)
            self.current_removed |= affects_open
            self.changed.add(rid)
            self.reload(rid)
            self.notice.setText(result)
        except (OSError, ValueError, KeyError) as exc:
            self.notice.setText(f"삭제하지 못했습니다. {exc}")
