"""Select untouched LCD readings in one review. No quality sign-off or saving here."""

import json
from dataclasses import dataclass
from math import isfinite

from PySide6 import QtCore as C
from PySide6 import QtWidgets as W

from .alignment import quality
from .domain import Pair, record_for
from .widgets import button, col, label, pixmap, row, tree


@dataclass(frozen=True)
class Candidate:
    pair: Pair
    cautions: tuple[str, ...]


def batch_candidates(run, analysis, pairs, pending=None):
    if not run or run.readonly:
        return []
    standalone = run.status == "video_only"
    if not standalone and not analysis.sync.aligned(run):
        return []
    touched = {e.reading_id for e in analysis.edits}
    readings = {r.reading_id: r for r in analysis.readings}
    highest = 0
    eligible = []
    for pair in pairs:
        if pair.source != "lcd" or (not standalone and pair.adc is None):
            continue
        kg = pair.display_kg
        if pair.approved:
            highest = max(highest, pair.approved_kg)
            continue
        if (
            pair.reading_id in touched
            or pair.corrected_kg is not None
            or kg is None
            or not isfinite(kg)
            or not 0 < kg < 100
        ):
            continue
        reading = readings[pair.reading_id]
        flags = [reading.warning] if reading.warning else []
        if pending and pair.reading_id in pending:
            flags.append(pending[pair.reading_id])
        # The first legible frame and the later frame used for verification can differ.
        frame = record_for(analysis.frames, pair.frame)
        if frame:
            flags.extend(frame.get("flags", []))
            if frame.get("warning"):
                flags.append(frame["warning"])
        if reading.evidence.startswith("{"):
            try:
                flags.extend(json.loads(reading.evidence).get("flags", []))
            except (ValueError, AttributeError, TypeError):
                flags.append("판독 근거 확인 필요")
        if not standalone:
            flags.extend(quality([int(v) for v in pair.window.split()]))
        if kg <= highest:
            flags.append("유지·감소")
        highest = max(highest, kg)
        eligible.append(Candidate(pair, tuple(dict.fromkeys(flags))))
    return eligible


class BatchReviewDialog(W.QDialog):
    def __init__(self, parent, candidates, crops=None):
        super().__init__(parent)
        self.setWindowTitle("판독 일괄 승인")
        self.setAttribute(C.Qt.WA_DeleteOnClose)
        self.resize(875, 590)
        self.candidates = candidates
        headers = ["프레임", "영상 시각", "LCD (kg)", "ADC", "검토 사항"]
        if crops:
            headers.insert(2, "보정된 LCD")
        self.table = tree(headers)
        self.table.setAccessibleName("승인할 판독 선택")
        self.table.setSelectionMode(W.QAbstractItemView.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setFrameShape(W.QFrame.NoFrame)
        self.table.setStyleSheet(
            "QTreeWidget::item {padding:5px;} QTreeWidget {alternate-background-color:#f3f7f9;}"
        )
        self.table.header().setSectionResizeMode(len(headers) - 1, W.QHeaderView.Stretch)
        for candidate in candidates:
            pair = candidate.pair
            text = " · ".join(candidate.cautions)
            columns = [
                pair.reading_id,
                f"{pair.t_read:.3f} 초",
                f"{pair.display_kg:.2f}",
                str(pair.adc) if pair.adc is not None else "—",
                text or "—",
            ]
            if crops:
                columns.insert(2, "")
            item = W.QTreeWidgetItem(columns)
            if text:
                item.setForeground(len(headers) - 1, C.Qt.darkRed)
                item.setToolTip(len(headers) - 1, text)
            item.setCheckState(0, C.Qt.Unchecked)
            self.table.addTopLevelItem(item)
            if crops and pair.frame in crops:
                picture = label()
                picture.setPixmap(
                    pixmap(crops[pair.frame]).scaledToHeight(50, C.Qt.SmoothTransformation)
                )
                picture.setAlignment(C.Qt.AlignCenter)
                item.setSizeHint(2, C.QSize(124, 54))
                self.table.setItemWidget(item, 2, picture)
        self.safe = button("주의 없는 항목", lambda: self.mark("safe"))
        self.select_all = button("전체 선택", lambda: self.mark("all"))
        self.clear = button("선택 해제", lambda: self.mark("none"))
        self.apply = button("선택 승인", self.accept, True)
        self.apply.setAutoDefault(False)
        self.count = label(name="readout")
        self.count.setWordWrap(True)
        self.table.itemChanged.connect(self.update_summary)
        self.mark("safe")
        note = "수정·제외 등 이력이 있거나 값이 미확정인 판독은 제외됩니다."
        if parent.main.run.status != "video_only":
            note += " ADC가 연결된 구간만 표시합니다."
            if parent.main.analysis.sync.lag_ms is None:
                note += " 표시 지연은 미확정이므로 0 ms로 가정합니다."
        explanation = label(note)
        explanation.setWordWrap(True)
        layout = col(
            label("판독 일괄 승인", "heading"),
            explanation,
            row(self.safe, self.select_all, self.clear, None, self.count),
            self.table,
            row(
                label("승인 후 ‘새 버전 저장’을 눌러야 기록됩니다."),
                None,
                button("취소", self.reject),
                self.apply,
            ),
        )
        layout.setContentsMargins(20, 18, 20, 18)
        self.setLayout(layout)

    def mark(self, mode):
        with C.QSignalBlocker(self.table):
            for i, candidate in enumerate(self.candidates):
                check = mode == "all" or (mode == "safe" and not candidate.cautions)
                self.table.topLevelItem(i).setCheckState(
                    0, C.Qt.Checked if check else C.Qt.Unchecked
                )
        self.update_summary()

    def selected(self):
        return [
            candidate
            for i, candidate in enumerate(self.candidates)
            if self.table.topLevelItem(i).checkState(0) == C.Qt.Checked
        ]

    def update_summary(self):
        items = self.selected()
        caution = sum(bool(item.cautions) for item in items)
        self.count.setText(
            f"{len(items)} / {len(self.candidates)}개 선택   ·   주의 {caution}개 포함"
        )
        self.apply.setText(f"선택한 {len(items)}개 승인")
        self.apply.setEnabled(bool(items))
