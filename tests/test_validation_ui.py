"""View held-out predictions and the corresponding stored training decisions."""

from PySide6.QtWidgets import QWidget

from grip_analysis.cross_validation import summarize
from grip_analysis.validation_ui import ValidationDialog
from grip_analysis.widgets import STYLE


def report(person=True, fail_log=False):
    groups = {
        f"{n:08x}abcdef": {
            "name": f"실험 {n + 1}",
            "sync": {"lag_ms": 125 if n % 2 else None},
            "points": [{}, {}, {}],
            "revision": "r000002",
        }
        for n in range(15)
    }
    people = {rid: f"측정자 {i // 3 + 1}" if person else "" for i, rid in enumerate(groups)}
    metadata = {"groups": groups, "people": people, "skipped": {"abcd1234567": "원본 무결성 오류"}}
    candidates = {"isotonic": {}, "linear": {}, "log": {"b": 110.245, "c": 0.041}, "torch": {}}
    best = "torch"
    sample = [(2, 1.5), (3, 1.9)]
    scores = {kind: summarize(sample, 3) for kind in candidates}
    scores[best] = summarize([(2, 1.9), (3, 2.99)], 3)
    cv = {}
    for key, block in (("loto", 1), ("lopo", 3)):
        folds = []
        ids = list(groups)
        for i in range(0, len(ids), block):
            if key == "lopo" and not person:
                break
            test = ids[i : i + block]
            failures = {}
            partial = scores.copy()
            if fail_log and not i:
                failures["log"] = "로그 회귀의 곡률을 결정할 수 없습니다."
                partial["log"] = summarize([], 3)
            folds.append(
                {
                    "test": test,
                    "train": sorted(groups.keys() - set(test)),
                    "failures": failures,
                    "scores": partial,
                }
            )
        cv[key] = {"folds": folds, "scores": scores, "best": best if folds else None}
    if not person:
        cv["lopo"]["reason"] = "측정자 미입력 15회"
    metrics = {
        "criterion": "lopo" if person else "loto",
        "winner": best,
        "assumed_zero_lag": list(groups)[::2],
        "cross_validation": cv,
        "fit_failures": {},
    }
    if fail_log:
        del candidates["log"]
        metrics["fit_failures"]["log"] = "기울기 오류"
    return metrics, metadata, candidates


def test_switch_detail_and_lag_history(qtbot):
    parent = QWidget()
    qtbot.addWidget(parent)
    parent.setStyleSheet(STYLE)
    dialog = ValidationDialog(parent, *report())
    dialog.open()
    assert dialog.summary.topLevelItemCount() == 8
    assert "선택" in dialog.summary.currentItem().text(9)
    assert dialog.details.topLevelItemCount() == 5
    assert dialog.details.topLevelItem(0).text(0) == "측정자 1"
    assert dialog.details.topLevelItem(0).text(1) == "12회 / 3회"
    assert "110.245" in dialog.formula.text() and "0.041" in dialog.formula.text()
    dialog.tabs.setCurrentIndex(1)
    assert dialog.inputs.topLevelItem(0).text(4) == "0 ms 가정"
    assert dialog.inputs.topLevelItem(1).text(4) == "125 ms"
    assert "원본 무결성 오류" in dialog.inputs.topLevelItem(15).text(5)
    dialog.summary.setCurrentItem(dialog.summary.topLevelItem(2))
    assert dialog.tabs.currentIndex() == 0
    assert dialog.details.topLevelItemCount() == 15
    assert dialog.details.topLevelItem(0).text(0) == "실험 1 · 00000000"
    assert dialog.details.topLevelItem(0).text(6) == "50.0%"
    assert "2 / 3" in dialog.details.topLevelItem(0).text(8)
    dialog.reject()


def test_missing_people_and_failed_log_fits(qtbot):
    dialog = ValidationDialog(None, *report(person=False, fail_log=True))
    qtbot.addWidget(dialog)
    dialog.open()
    assert dialog.summary.topLevelItemCount() == 4
    assert "측정자 미입력" in dialog.notice.text()
    assert "기울기 오류" in dialog.formula.text()
    log = dialog.summary.topLevelItem(2)
    assert "실패 1회" in log.text(9)
    dialog.summary.setCurrentItem(log)
    assert "곡률" in dialog.details.topLevelItem(0).text(9)
    assert dialog.details.topLevelItem(0).text(2) == "—"
