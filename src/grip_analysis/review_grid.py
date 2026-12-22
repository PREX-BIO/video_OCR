"""Chronological overview of every LCD reading, independent of the review filter."""

from collections import Counter

from PySide6 import QtCore as C
from PySide6 import QtWidgets as W

from .widgets import col, label, row

# Each state has a symbol as well as a colour, shared with the detail badge.
STYLES = {
    "확인 필요": ("!", "#894400", "#fff0d5"),
    "자동 승인": ("✓", "#006658", "#dcf4ec"),
    "승인": ("✓", "#174d8b", "#e2efff"),
    "수정 승인": ("✓", "#623c96", "#eee7ff"),
    "제외": ("×", "#546473", "#e7edf1"),
    "범위 밖": ("–", "#636f79", "#f4f6f7"),
    "정렬 대기": ("…", "#636f79", "#f4f6f7"),
}


def badge(widget, status, suffix=""):
    mark, color, bg = STYLES[status]
    widget.setText(f"{mark}  {status}{suffix}")
    widget.setStyleSheet(
        f"color:{color};background:{bg};border-radius:5px;padding:3px 7px;font-weight:600;"
    )


class ReadingGrid(W.QWidget):
    picked = C.Signal(int)

    def __init__(self):
        super().__init__()
        self.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Fixed)
        self.heading = W.QToolButton()
        self.heading.setCheckable(True)
        self.heading.setChecked(True)
        self.heading.setToolButtonStyle(C.Qt.ToolButtonTextBesideIcon)
        self.heading.setArrowType(C.Qt.DownArrow)
        self.heading.setToolTip("전체 판독을 접거나 펼칩니다.")
        self.heading.setStyleSheet(
            "QToolButton {border:none;font-weight:700;color:#193247;} QToolButton:hover {color:#00776a;}"
        )
        self.heading.toggled.connect(self.expand)
        self.legend = {state: label() for state in STYLES}
        self.area = W.QScrollArea()
        self.area.setWidgetResizable(True)
        self.area.setFocusPolicy(C.Qt.NoFocus)
        self.area.setHorizontalScrollBarPolicy(C.Qt.ScrollBarAlwaysOff)
        self.area.setFrameShape(W.QFrame.NoFrame)
        content = W.QWidget()
        self.grid = W.QGridLayout(content)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(3)
        self.arrangement = (0, 0)
        self.area.setWidget(content)
        box = col(row(self.heading, None, *self.legend.values()), self.area)
        box.setSpacing(6)
        self.setLayout(box)
        self.cells = []
        self.group = W.QButtonGroup(self)
        self.group.idClicked.connect(self.picked)

    def expand(self, opened):
        self.heading.setArrowType(C.Qt.DownArrow if opened else C.Qt.RightArrow)
        self.area.setVisible(opened)
        if opened:
            C.QTimer.singleShot(0, self, self.reveal_current)

    def populate(self, pairs, states, reasons):
        self.setVisible(bool(pairs))
        self.heading.setText(f"전체 판독 {len(pairs)}개  ·  kg")
        counts = Counter(states)
        for state, chip in self.legend.items():
            chip.setVisible(bool(counts[state]))
            if counts[state]:
                badge(chip, state, f" {counts[state]}")
        while len(self.cells) > len(pairs):
            cell = self.cells.pop()
            self.group.removeButton(cell)
            self.grid.removeWidget(cell)
            cell.hide()
            cell.deleteLater()
        for i, (p, state) in enumerate(zip(pairs, states, strict=True)):
            if i == len(self.cells):
                cell = W.QToolButton()
                cell.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Fixed)
                cell.setCursor(C.Qt.PointingHandCursor)
                cell.setCheckable(True)
                cell.setFocusPolicy(C.Qt.NoFocus)
                self.group.addButton(cell, i)
                self.cells.append(cell)
            cell = self.cells[i]
            mark, color, bg = STYLES[state]
            kg = p.corrected_kg if p.corrected_kg is not None else p.display_kg
            value = "—" if kg is None else f"{kg:.2f}"
            cell.setText(f"{mark} {value}")
            title = f"{i + 1}번  ·  {p.reading_id}  ·  {p.t_read:.3f}초  ·  {value} kg  ·  {state}"
            cell.setAccessibleName(title)
            reason = reasons.get(p.reading_id) or p.reason
            cell.setToolTip(title + ("\n" + reason if reason else ""))
            if cell.property("state") != state:
                cell.setProperty("state", state)
                cell.setStyleSheet(
                    "QToolButton {border:2px solid transparent;border-radius:5px;"
                    f"font-size:12px;font-weight:600;background:{bg};color:{color};}}"
                    "QToolButton:hover {border-color:#7897aa;}"
                    "QToolButton:checked {border-color:#142f45;}"
                )
        self.arrange()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.arrange()

    def arrange(self):
        # Fit a full 10 s run (around 81 display updates) in the normal window.
        # Narrow windows keep readable numbers and scroll vertically instead.
        count = len(self.cells)
        columns = min(12 if count > 60 else 10, max(1, (self.width() - 16) // 58))
        if self.arrangement == (count, columns):
            return
        old_columns = self.arrangement[1]
        self.arrangement = (count, columns)
        for col_index in range(max(old_columns, columns)):
            self.grid.setColumnStretch(col_index, int(col_index < columns))
        rows = (count + columns - 1) // columns
        height = 24 if rows > 6 else 28
        for cell in self.cells:
            self.grid.removeWidget(cell)
        for i, cell in enumerate(self.cells):
            cell.setFixedHeight(height - self.grid.spacing())
            self.grid.addWidget(cell, *divmod(i, columns))
        self.area.widget().setMinimumHeight(rows * height)
        self.area.setFixedHeight(min(rows * height, 168))
        # Qt recalculates the scroll range after delivering the new layout.
        C.QTimer.singleShot(0, self, self.reveal_current)

    def reveal_current(self):
        if cell := self.group.checkedButton():
            self.area.ensureWidgetVisible(cell, 0, 2)

    def select(self, index):
        cell = self.cells[index]
        cell.setChecked(True)
        self.reveal_current()
