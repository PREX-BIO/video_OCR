"""GripRamp desktop application. No acquisition or training at startup."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from PySide6 import QtCore as C
from PySide6 import QtWidgets as W

from .capture_ui import Capture
from .demo import DemoMovie, create_demo
from .domain import Analysis
from .measurement import open_recording
from .qt_runtime import prepare_plugins
from .review_ui import Review
from .run_manager import RunManager, status
from .storage import Store
from .training_ui import Training
from .video_ui import Video
from .widgets import STYLE, Task, button, col, label, panel, row, run_label


class Window(W.QMainWindow):
    def __init__(self, root, demo=False):
        super().__init__()
        self.setWindowTitle("GripRamp  ·  악력계 분석" + ("    [합성 데모]" if demo else ""))
        self.resize(1260, 820)
        self.store = Store(root)
        self.demo = demo
        self.run = self.movie = self.worker = self.viewer = None
        self.revision = None
        self.preview_generation = 0
        self.pending = None
        self.dirty = False
        self.samples = []
        self.analysis = Analysis()
        self.setStyleSheet(STYLE)
        self.badge = label("합성 데이터   /   데모" if demo else "로컬 저장", "badge")
        self.nav = []
        for i, text in enumerate(["01   측정", "02   영상 정렬", "03   신호 검토", "04   보정표"]):
            tab = button(text, lambda k=i: self.goto(k))
            tab.setCheckable(True)
            self.nav.append(tab)
        nav = panel(
            label("   GripRamp     "),
            *self.nav,
            None,
            self.badge,
            label(" "),
            name="nav",
            horizontal=True,
            padding=0,
        )
        self.stack = W.QStackedWidget()
        self.capture = Capture(self)
        self.video = Video(self)
        self.review = Review(self)
        self.training = Training(self)
        for page in [self.capture, self.video, self.review, self.training]:
            self.stack.addWidget(page)
        self.summary = label("저장 위치 선택 또는 기존 회차 열기")
        self.summary.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Preferred)
        self.home = button("저장 위치", self.choose_root)
        self.home.setToolTip(str(self.store.root))
        self.home.setDisabled(demo)
        self.browser = button("회차 열기 · 관리", self.choose_run)
        self.browser.setToolTip("회차 이름을 변경하거나 저장된 회차와 분석 버전을 열고 삭제합니다.")
        body = col(row(self.summary, self.home, self.browser), self.stack)
        body.setContentsMargins(22, 4, 22, 8)
        outer = W.QWidget()
        outer.setLayout(col(nav, body))
        self.setCentralWidget(outer)
        self.stop = button("중단", self.cancel)
        self.statusBar().addPermanentWidget(self.stop)
        self.stop.hide()
        self.video.reset()
        if demo:
            self.open_run(create_demo(self.store).run_id)
            self.message(
                "합성 데모   ·   휠로 확대하고 좌우 드래그 또는 가로 스크롤로 이동하세요. 종료 시 데모 기록은 삭제됩니다."
            )
        else:
            self.goto(0)
            self.message(f"저장 위치   {self.store.root}")

    def message(self, text):
        self.statusBar().showMessage(str(text))

    def busy(self, text, work, done, progress=None, cancellable=True):
        if self.worker:
            return
        self.message(text)
        self.centralWidget().setDisabled(True)
        self.stop.setVisible(cancellable)
        self.worker = Task(work, done)
        if progress:
            self.worker.progress.connect(progress, C.Qt.QueuedConnection)
        self.worker.finished.connect(self.complete)
        self.worker.start()

    def cancel(self):
        if self.worker:
            self.worker.stop.set()
            self.message("중단 처리 중")

    @C.Slot()
    def complete(self):
        task, self.worker = self.worker, None
        self.centralWidget().setEnabled(True)
        self.stop.hide()
        self.message("")
        try:
            if task.error:
                self.message(task.error)
            else:
                task.done(task.result)
        except (ValueError, OSError, RuntimeError) as exc:
            self.message(str(exc))
        task.deleteLater()

    def preview(self, work, done):
        self.preview_generation += 1
        self.pending = (work, done, self.preview_generation)
        if not self.viewer:
            self.start_preview()

    def start_preview(self):
        work, done, generation = self.pending
        self.pending = None
        self.viewer = Task(lambda *_: work(), done)
        self.viewer.generation = generation
        self.viewer.finished.connect(self.finish_preview)
        self.viewer.start()

    @C.Slot()
    def finish_preview(self):
        task, self.viewer = self.viewer, None
        if task.generation == self.preview_generation:
            if task.error:
                self.message(task.error)
            else:
                task.done(task.result)
        task.deleteLater()
        if self.pending:
            self.start_preview()

    def goto(self, index):
        if index != 0 and self.capture.deadline is not None:
            self.capture.abort()
        if index == 2 and self.video.needs_analysis():
            index = 1
        for i, b in enumerate(self.nav):
            b.setChecked(i == index)
        self.stack.setCurrentIndex(index)
        if index == 1:
            self.video.seek(self.video.slider.value())
        if index == 2:
            current = self.review.current_index()
            self.review.refresh(16 if self.run and self.run.synthetic and current < 0 else current)
        if index == 3:
            self.training.refresh()
            if self.dirty:
                self.message(
                    "한 회차 분석에서 현재 편집본을 조회할 수 있습니다. 일괄 학습은 저장된 버전만 사용합니다."
                )

    def may_leave(self):
        if self.video.draft is not None:
            reply = W.QMessageBox.question(
                self,
                "영상 설정 변경",
                "아직 판독하지 않은 영상 설정을 취소할까요?",
                W.QMessageBox.Discard | W.QMessageBox.Cancel,
                W.QMessageBox.Cancel,
            )
            if reply != W.QMessageBox.Discard:
                return False
            self.video.reset()
        if not self.dirty:
            return True
        reply = W.QMessageBox.question(
            self,
            "분석 변경 사항",
            "현재 분석을 새 버전으로 저장할까요?",
            W.QMessageBox.Save | W.QMessageBox.Discard | W.QMessageBox.Cancel,
            W.QMessageBox.Save,
        )
        return reply == W.QMessageBox.Discard or (reply == W.QMessageBox.Save and self.save())

    def choose_root(self):
        if self.capture.deadline is not None:
            self.capture.abort()
        if not self.may_leave():
            return
        path = W.QFileDialog.getExistingDirectory(self, "저장 위치 선택", str(self.store.root))
        if path:
            try:
                self.store = Store(path)
            except OSError as exc:
                self.message(str(exc))
                return
            self.capture.ready()
            self.home.setToolTip(path)
            self.clear_run()
            self.message(path)

    def clear_run(self):
        self.preview_generation += 1
        self.pending = None
        self.run = self.movie = self.revision = None
        self.samples, self.analysis, self.dirty = [], Analysis(), False
        self.review.clear_batch_undo()
        self.video.reset()
        self.review.refresh()
        self.summary.setText("저장 위치 선택 또는 기존 회차 열기")
        self.summary.setToolTip("")
        self.goto(0)

    def choose_run(self):
        if self.worker:
            return
        if self.capture.deadline is not None:
            self.capture.abort()
        try:
            dialog = RunManager(self)
            try:
                dialog.exec()
                self.finish_management(dialog)
            finally:
                dialog.deleteLater()
        except (ValueError, OSError, KeyError) as exc:
            self.message(str(exc))

    def finish_management(self, dialog):
        # Browsing or removing an unrelated snapshot must not discard a draft.
        resume = None
        if dialog.changed:
            rid = self.run.run_id if self.run else None
            if self.capture.last_run_id in dialog.changed - dialog.records.keys():
                self.capture.clear_result()
            if dialog.current_removed:
                self.clear_run()
                if rid in dialog.records:
                    resume = (rid, None)
            elif rid in dialog.changed:
                self.run = self.store.run(rid)
                self.describe(self.revision or "")
            if self.stack.currentWidget() is self.training:
                self.training.refresh()
            self.message(dialog.notice.text())
        if dialog.requested:
            if self.may_leave():
                self.open_run(*dialog.requested)
        elif resume:
            self.open_run(*resume)

    def open_run(self, run_id, revision=None, movie=None):
        if revision is None:
            versions = self.store.revisions(run_id)
            revision = versions[-1] if versions else None
        run = self.store.run(run_id)
        samples = self.store.samples(run_id)
        analysis = self.store.load(run_id, revision)
        self.preview_generation += 1
        self.run, self.samples, self.analysis = run, samples, analysis
        self.revision = revision
        self.dirty = False
        self.movie = DemoMovie() if self.run.synthetic else movie
        self.describe(revision or "")
        self.review.clear_batch_undo()
        self.review.picker.clear()
        self.video.reset()
        self.goto(2 if self.analysis.readings or self.run.readonly or self.run.synthetic else 1)
        self.message(self.run.reason)
        if self.analysis.sync.video and not self.movie:
            folder = self.store.folder(run_id)
            self.busy(
                "영상 확인 중",
                lambda emit, stop: open_recording(folder, analysis, stop),
                self.reconnected,
            )

    def reconnected(self, movie):
        self.movie = movie
        self.video.reset()
        if movie.review:
            self.message("원본을 확인할 수 없어 보관한 측정 구간을 열었습니다.")
        if self.stack.currentIndex() == 2:
            self.review.locate.setEnabled(bool(self.review.pairs))
            self.review.select(self.review.current_index())

    def describe(self, revision):
        run = self.run
        details = (
            f"{run.conditions.sensor} / {run.conditions.resistance} / {run.conditions.voltage} / {run.conditions.mount}"
            if run.conditions
            else "ADC 없음"
        )
        self.summary.setText(
            f"{run_label(run)}   {revision}    ·    {status(run)}     /     {details}"
        )
        self.summary.setToolTip(
            f"{self.store.folder(run.run_id)}\n{run.name}\n{run.reason}".strip()
        )

    def save(self):
        if not self.run or self.run.readonly or self.video.needs_analysis():
            return False
        try:
            rev = self.store.save(self.run.run_id, self.analysis)
            self.review.clear_batch_undo()
            self.run = self.store.run(self.run.run_id)
            self.revision = rev
            self.describe(rev)
            self.dirty = False
            self.review.show_saved_state()
            self.message(f"{rev} 저장 완료")
            return True
        except (OSError, ValueError) as exc:
            self.message(str(exc))
            return False

    def closeEvent(self, event):
        if self.worker:
            event.ignore()
            self.message("진행 중인 작업이 끝난 후 종료하세요.")
            return
        if not self.demo and not self.may_leave():
            event.ignore()
            return
        if self.viewer:
            self.pending = None
            self.viewer.wait()
        if self.capture.receiver:
            self.capture.timer.stop()
            self.capture.deadline = None
            self.capture.receiver.close()
        event.accept()


def main():
    parser = argparse.ArgumentParser(description="GripRamp 분석")
    parser.add_argument("--demo", action="store_true", help="합성 검토 화면 열기")
    parser.add_argument("--latest", action="store_true", help="최근 분석 회차 열기")
    parser.add_argument("--data", type=Path, default=Path("data"), help="저장 폴더")
    args = parser.parse_args()
    plugin_dir = prepare_plugins()
    app = W.QApplication(sys.argv[:1])
    app.setApplicationName("GripRamp")
    temp = TemporaryDirectory(prefix="grip-demo-") if args.demo else None
    if not app.screens():
        print(
            "화면에 연결할 수 없습니다. 오프스크린 시험은 QT_QPA_PLATFORM=offscreen 으로 실행하세요.",
            file=sys.stderr,
        )
        return 1
    window = Window(temp.name if temp else args.data.resolve(), args.demo)
    window.show()
    if args.latest and not args.demo:
        try:
            for run in window.store.list_runs():
                if window.store.revisions(run.run_id):
                    window.open_run(run.run_id)
                    break
        except (OSError, ValueError, KeyError) as exc:
            window.message(f"최근 회차를 열 수 없습니다 · {exc}")
    if args.demo and app.platformName() == "offscreen":
        C.QTimer.singleShot(1500, window.close)
    code = app.exec()
    if plugin_dir:
        plugin_dir.cleanup()
    if temp:
        temp.cleanup()
    return code


if __name__ == "__main__":
    sys.exit(main())
