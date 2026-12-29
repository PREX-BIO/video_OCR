"""Exercise the real run browser and its confirmation dialogs with disposable recordings."""

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QInputMethodEvent
from PySide6.QtWidgets import QApplication

from grip_analysis.app import Window
from grip_analysis.domain import Analysis, Reading, Run, Sync
from grip_analysis.run_manager import DeleteDialog, RenameDialog, RunManager


@pytest.fixture
def window(qtbot, store, condition):
    run = Run(condition, status="complete", complete=True, count=500, led_us=10_000_000)
    raw = store.create(run)
    (raw / "adc.csv").write_text(
        "index,elapsed_us,adc\n" + "".join(f"{i},{i * 20000},{i + 20}\n" for i in range(500))
    )
    for kg in (1.0, 2.0, 3.0):
        store.save(run.run_id, Analysis(Sync(1, 11), [Reading(1, 2, kg)]))
    w = Window(store.root)
    qtbot.addWidget(w, before_close_func=lambda w: setattr(w, "dirty", False))
    w.show()
    w.open_run(run.run_id)
    return w


def modal(button, kind, action):
    """Drive a nested exec() and always exit its event loop, even on assertion failure."""
    seen = []

    def interact():
        dialog = QApplication.activeModalWidget()
        try:
            assert isinstance(dialog, kind)
            action(dialog)
            seen.append(True)
        finally:
            if dialog and dialog.isVisible():
                dialog.reject()

    assert button.isEnabled()
    QTimer.singleShot(0, interact)
    button.click()
    assert seen


def test_open_specific_version_and_cancel(window):
    def select(manager):
        assert manager.versions.currentItem().text(1) == "r000003"
        assert not manager.remove_versions.isEnabled()
        manager.versions.setCurrentItem(manager.versions.topLevelItem(1))
        manager.open_button.click()

    modal(window.browser, RunManager, select)
    assert window.revision == "r000002" and window.analysis.readings[0].kg == 2
    modal(window.browser, RunManager, lambda manager: manager.close_button.click())
    assert window.revision == "r000002" and not window.dirty


def test_bulk_remove_old_versions_keeps_current_draft(window):
    rid = window.run.run_id
    draft = window.analysis
    draft.change("F001", "correct", 3.75)
    window.dirty = True
    window.goto(3)

    def manage(manager):
        manager.select_old.click()
        assert set(manager.selected_versions()) == {"r000001", "r000002"}
        manager.clear_checks.click()
        assert not manager.remove_versions.isEnabled()
        manager.select_old.click()
        modal(manager.remove_versions, DeleteDialog, lambda d: d.cancel.click())
        assert len(window.store.revisions(rid)) == 3
        modal(manager.remove_versions, DeleteDialog, lambda d: d.confirm.click())
        assert manager.versions.topLevelItemCount() == 1 and not manager.selected_versions()
        manager.close_button.click()

    modal(window.browser, RunManager, manage)
    assert window.store.revisions(rid) == ["r000003"]
    assert window.dirty and window.analysis is draft and draft.edits[-1].kg == 3.75
    assert window.training.single.version_box.findData("r000002") == -1


def test_active_version_falls_back_then_returns_to_original_adc(window):
    rid = window.run.run_id
    samples = window.samples.copy()

    def remove_active(manager):
        manager.versions.currentItem().setCheckState(0, Qt.Checked)
        modal(manager.remove_versions, DeleteDialog, lambda d: d.confirm.click())
        manager.close_button.click()

    for remaining in (2, 1):
        modal(window.browser, RunManager, remove_active)
        assert window.revision == f"r{remaining:06d}"
        assert window.analysis.readings[0].kg == remaining
    modal(window.browser, RunManager, remove_active)
    assert window.run.run_id == rid and window.samples == samples
    assert not window.revision and not window.analysis.readings
    assert window.stack.currentWidget() is window.video and window.video.attach.isEnabled()


def test_changing_run_clears_delete_selection_and_keeps_unrelated_edits(window, condition):
    current = window.run
    other = Run(condition)
    window.store.create(other)
    edited = window.analysis
    edited.change("F001", "correct", 4.5)
    window.dirty = True

    def manage(manager):
        manager.select_old.click()
        manager.runs.setCurrentItem(manager.runs.topLevelItem(0))
        assert manager.run == other and not manager.remove_versions.isEnabled()
        assert not manager.remove_run.isEnabled()
        manager.runs.currentItem().setCheckState(0, Qt.Checked)
        modal(manager.remove_run, DeleteDialog, lambda d: d.confirm.click())
        manager.close_button.click()

    modal(window.browser, RunManager, manage)
    assert window.store.list_runs() == [current]
    assert window.analysis is edited and window.dirty and window.revision == "r000003"


@pytest.mark.parametrize("sibling", [False, True])
def test_whole_run_delete_requires_explicit_discard(window, condition, sibling):
    rid = window.run.run_id
    other = Run(condition)
    if sibling:
        window.store.create(other)
    window.capture.last_run_id = rid
    window.dirty = True

    def verify_and_cancel(confirm):
        assert confirm.discard.isVisible() and not confirm.confirm.isEnabled()
        assert confirm.cancel.isDefault()
        confirm.cancel.click()

    def discard(confirm):
        confirm.discard.click()
        assert confirm.confirm.isEnabled()
        confirm.confirm.click()

    def manage(manager):
        manager.runs.currentItem().setCheckState(0, Qt.Checked)
        modal(manager.remove_run, DeleteDialog, verify_and_cancel)
        assert window.store.folder(rid).is_dir() and window.dirty
        modal(manager.remove_run, DeleteDialog, discard)
        assert not manager.remove_run.isEnabled()
        assert manager.open_button.isEnabled() == sibling
        manager.close_button.click()

    modal(window.browser, RunManager, manage)
    assert window.store.list_runs() == ([other] if sibling else [])
    assert window.run is None and window.revision is None and window.movie is None
    assert not window.samples and not window.review.pairs and not window.dirty
    assert window.stack.currentWidget() is window.capture and not window.capture.last_run_id


def test_checked_runs_independent_from_highlight_and_version_checks(window, condition):
    current = window.run
    others = [Run(condition, name="왼손") for _ in range(2)]
    for other in others:
        window.store.create(other)
    draft = window.analysis
    window.dirty = True

    def manage(manager):
        assert not manager.selected_runs() and not manager.remove_run.isEnabled()
        manager.select_all_runs.click()
        assert len(manager.selected_runs()) == 3
        manager.clear_runs.click()
        assert not manager.remove_run.isEnabled()
        for index in (0, 1):
            item = manager.runs.topLevelItem(index)
            manager.runs.setCurrentItem(item)
            item.setCheckState(0, Qt.Checked)
        manager.runs.setCurrentItem(manager.runs.topLevelItem(2))
        assert manager.run == current
        manager.select_old.click()
        assert set(manager.selected_runs()) == {r.run_id for r in others}
        assert "선택 2개" in manager.run_selection.text()

        def check(d):
            assert not d.discard.isVisible()
            text = d.targets.toPlainText()
            assert text.count("왼손") == 2 and current.run_id[:8] not in text
            assert all(r.run_id[:8] in text for r in others)
            d.cancel.click()

        modal(manager.remove_run, DeleteDialog, check)
        assert len(window.store.list_runs()) == 3
        modal(manager.remove_run, DeleteDialog, lambda d: d.confirm.click())
        assert not manager.selected_runs() and not manager.remove_run.isEnabled()
        assert manager.run == current
        manager.close_button.click()

    modal(window.browser, RunManager, manage)
    assert window.analysis is draft and window.dirty
    assert window.store.list_runs() == [current]
    assert len(window.store.revisions(current.run_id)) == 3


def test_all_runs_including_unsaved_open_one_require_discard(window, condition):
    opened = window.run.run_id
    window.store.create(Run(condition, name="오른손"))
    window.capture.last_run_id = opened
    window.dirty = True

    def discard(dialog):
        assert opened[:8] in dialog.targets.toPlainText()
        assert "현재 열림" in dialog.targets.toPlainText()
        assert dialog.cancel.isDefault() and not dialog.confirm.isEnabled()
        dialog.discard.click()
        dialog.confirm.click()

    def manage(manager):
        manager.runs.setCurrentItem(manager.runs.topLevelItem(0))
        assert manager.run.run_id != opened
        manager.select_all_runs.click()
        modal(manager.remove_run, DeleteDialog, discard)
        assert not manager.records and not manager.selected_runs()
        assert not manager.select_all_runs.isEnabled() and not manager.rename_button.isEnabled()
        manager.close_button.click()

    modal(window.browser, RunManager, manage)
    assert window.run is None and not window.dirty
    assert not window.capture.last_run_id and not window.store.list_runs()


def test_rename_commits_korean_composition_before_dialog_closes(window):
    rid = window.run.run_id
    window.run = window.store.rename_run(rid, "이전 이름")

    def save(dialog):
        dialog.name.selectAll()
        QApplication.sendEvent(dialog.name, QInputMethodEvent("한", []))
        dialog.save.click()

    def manage(manager):
        modal(manager.rename_button, RenameDialog, save)
        assert manager.runs.currentItem().text(1) == "한"
        manager.close_button.click()

    modal(window.browser, RunManager, manage)
    assert window.run.name == window.store.run(rid).name == "한"


def test_rename_without_losing_draft_and_selection(window):
    rid = window.run.run_id
    draft = window.analysis
    draft.change("F001", "correct", 4.25)
    window.dirty = True
    window.goto(3)

    def save(d):
        d.name.setText("  오른손   2차 ")
        d.save.click()

    def manage(manager):
        manager.select_old.click()
        manager.select_all_runs.click()
        modal(manager.rename_button, RenameDialog, save)
        assert manager.runs.currentItem().text(1) == "오른손 2차"
        assert manager.selected_runs() == [rid] and len(manager.selected_versions()) == 2
        modal(manager.rename_button, RenameDialog, lambda d: d.reject())
        modal(manager.remove_versions, DeleteDialog, lambda d: d.confirm.click())
        assert manager.selected_runs() == [rid]
        manager.close_button.click()

    modal(window.browser, RunManager, manage)
    assert window.store.run(rid).name == window.run.name == "오른손 2차"
    assert window.dirty and window.analysis is draft and draft.edits[-1].kg == 4.25
    assert window.revision == "r000003" and window.store.revisions(rid) == ["r000003"]
    assert "오른손 2차" in window.summary.text()
    assert "오른손 2차" in window.training.single.source.currentText()
    assert "오른손 2차" in window.training.choices.topLevelItem(0).text(0)


def test_narrow_browser_and_keyboard_check_legacy_video(window, qtbot):
    video = Run(None, status="video_only", video="IMG_0001.MOV")
    window.store.create(video)
    manager = RunManager(window)
    qtbot.addWidget(manager)
    manager.resize(920, 490)
    manager.show()
    qtbot.waitUntil(lambda: manager.runs.columnWidth(1) >= 80)
    item = manager.runs.topLevelItem(0)
    assert item.text(1) == "IMG_0001.MOV"
    manager.runs.setCurrentItem(item, 0)
    assert not manager.selected_runs()
    qtbot.keyClick(manager.runs, Qt.Key_Space)
    assert manager.selected_runs() == [video.run_id]
    qtbot.keyClick(manager.runs, Qt.Key_Space)
    assert not manager.selected_runs()
    manager.reject()


def test_change_during_confirmation_keeps_all_runs(window, condition):
    other = Run(condition, name="추가 측정")
    window.store.create(other)

    def change(dialog):
        window.store.rename_run(other.run_id, "재확인")
        dialog.confirm.click()

    def manage(manager):
        manager.select_all_runs.click()
        modal(manager.remove_run, DeleteDialog, change)
        assert "변경" in manager.notice.text()
        assert not manager.current_removed and not manager.changed
        manager.close_button.click()

    modal(window.browser, RunManager, manage)
    assert window.store.run(other.run_id).name == "재확인"
    assert window.store.run(window.run.run_id) == window.run
