"""Exercise batch decisions against a private, synthetic review history."""

from copy import deepcopy
from dataclasses import replace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog

from grip_analysis.app import Window
from grip_analysis.batch_review import BatchReviewDialog
from grip_analysis.domain import Analysis, Reading, Run, Sync
from grip_analysis.storage import read_csv


@pytest.fixture
def window(qtbot, tmp_path, condition):
    w = Window(tmp_path / "session")
    qtbot.addWidget(w, before_close_func=lambda win: setattr(win, "dirty", False))
    run = Run(condition, status="complete", complete=True, count=500, led_us=10_000_000)
    raw = w.store.create(run)
    (raw / "adc.csv").write_text(
        "index,elapsed_us,adc\n" + "".join(f"{i},{i * 20000 + 8},{100 + i}\n" for i in range(500))
    )
    # The LED is on from 1 to 11 s. Only frames 2 and 3 are clean, untouched candidates.
    readings = [Reading(i, i, i / 2, text=f"{i / 2:.2f}") for i in range(13)]
    readings[4] = replace(readings[4], warning="잔상 의심")
    readings[5] = Reading(5, 5, None, warning="소수점 위치 불명확")
    readings[10] = replace(readings[10], source="estimate")
    readings[1] = Reading(1, 1, None)
    readings[11] = Reading(11, 11, None)
    data = Analysis(Sync(1, 11, 0), readings)
    data.change("F006", "exclude")
    data.change("F007", "correct", 3.51)
    data.change("F007", "invalidate")
    data.change("F008", "approve")
    data.change("F008", "invalidate")
    data.change("F009", "approve")
    data.sync.confirmed = True
    revision = w.store.save(run.run_id, data)
    w.open_run(run.run_id, revision)
    w.show()
    return w


def open_batch(w):
    assert w.review.batch.isEnabled()
    w.review.batch.click()
    dialog = w.review.findChild(BatchReviewDialog)
    assert dialog and dialog.isVisible() and dialog.isModal()
    return dialog


def rows(dialog):
    items = (dialog.table.topLevelItem(i) for i in range(dialog.table.topLevelItemCount()))
    return {item.text(0).split()[0]: item for item in items}


def checked(dialog):
    return {key for key, item in rows(dialog).items() if item.checkState(0) == Qt.Checked}


def test_cancel_and_optional_warning_selection(window):
    before = deepcopy(window.analysis)
    dialog = open_batch(window)
    assert checked(dialog) == {"F002", "F003"}
    dialog.select_all.click()
    assert checked(dialog) == {"F002", "F003", "F004"}
    dialog.clear.click()
    assert not checked(dialog) and not dialog.apply.isEnabled()
    dialog.reject()
    assert window.analysis == before and not window.dirty
    assert not window.review.batch_undo.isEnabled()


def test_select_all_keeps_manual_decisions_and_undo_restores_snapshot(window):
    before = deepcopy(window.analysis)
    dialog = open_batch(window)
    dialog.select_all.click()
    dialog.apply.click()
    reviews = window.review
    added = window.analysis.edits[len(before.edits) :]
    assert len(added) == 3 and all(e.action == "approve" for e in added)
    assert {e.reading_id for e in added} == {"F002", "F003", "F004"}
    assert reviews.pairs[7].corrected_kg == 3.51
    assert {p.frame for p in reviews.pairs if p.approved} == {2, 3, 4, 9}
    assert window.dirty and not window.analysis.sync.confirmed
    assert not reviews.confirm.isChecked() and reviews.batch_undo.isEnabled()
    assert window.store.revisions(window.run.run_id) == ["r000001"]
    assert window.store.load(window.run.run_id) == before
    reviews.batch_undo.click()
    assert window.analysis == before and not window.dirty
    assert not reviews.batch_undo.isEnabled()


@pytest.mark.parametrize("save", [False, True])
def test_partial_selection_undo_expires_on_edit_or_save(window, save):
    dialog = open_batch(window)
    rows(dialog)["F003"].setCheckState(0, Qt.Unchecked)
    dialog.apply.click()
    review = window.review
    assert review.pairs[2].approved and not review.pairs[3].approved
    assert review.batch_undo.isEnabled()
    if save:
        review.save.click()
        assert window.store.revisions(window.run.run_id) == ["r000001", "r000002"]
        assert window.store.load(window.run.run_id) == window.analysis
    else:
        review.select(3)
        review.exclude.click()
    assert not review.batch_undo.isEnabled()


def test_batch_disabled_readonly(window):
    window.run = replace(window.run, complete=False, status="incomplete")
    window.review.refresh()
    assert not window.review.batch.isEnabled() and not window.review.batch_undo.isEnabled()


def test_batch_preserves_pending_lag_and_earlier_unsaved_edit(window):
    review = window.review
    window.analysis.sync.lag_ms = None
    review.refresh(3)
    review.exclude.click()
    before = deepcopy(window.analysis)
    dialog = open_batch(window)
    dialog.select_all.click()
    assert checked(dialog) == {"F002", "F004"}
    dialog.apply.click()
    assert window.analysis.sync.lag_ms is None
    assert review.confirm.isEnabled() and review.export_btn.isEnabled()
    assert not review.confirm.isChecked()
    review.batch_undo.click()
    assert window.dirty and window.analysis == before


def test_unknown_lag_keeps_confirmation_and_exports_assumption(window, tmp_path, monkeypatch):
    review = window.review
    original = window.store.load(window.run.run_id, "r000001")
    adc = review.pairs[9].adc
    window.video.lag.setValue(-1)
    review.refresh(9)
    assert "0 ms 가정" in window.video.lag.specialValueText()
    assert "0 ms 가정" in review.subtitle.text() and "0 ms 가정" in review.info.text()
    assert review.confirm.isEnabled() and not review.confirm.isChecked()
    review.confirm.click()
    review.save.click()
    saved = window.store.load(window.run.run_id)
    assert saved.sync.confirmed and saved.sync.lag_ms is None
    assert saved.edits == original.edits
    assert window.store.load(window.run.run_id, "r000001") == original
    path = tmp_path / "pairs.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(path), ""))
    review.export_btn.click()
    record = next(row for row in read_csv(path) if row["reading_id"] == "F009")
    assert record["lag_ms"] == "" and "지연 미확정" in record["reason"]
    assert float(record["adc"]) == adc and record["t_adc_ms"] == record["t_led_ms"]


def test_unknown_lag_does_not_replace_missing_led_time(window):
    window.analysis.sync = Sync(1, None)
    window.review.refresh()
    assert not window.review.confirm.isEnabled()
    assert not window.review.export_btn.isEnabled()


def test_standalone_approves_without_adc_or_quality_confirmation(window):
    run = Run(None, status="video_only")
    window.store.create(run)
    a = Analysis(readings=[Reading(5, 0.1, 0.53), Reading(11, 0.2, 1.05)])
    window.store.save(run.run_id, a)
    window.open_run(run.run_id)
    dialog = open_batch(window)
    dialog.select_all.click()
    dialog.apply.click()
    assert all(p.approved and p.adc is None for p in window.review.pairs)
    assert not window.review.confirm.isEnabled() and not window.analysis.sync.confirmed
