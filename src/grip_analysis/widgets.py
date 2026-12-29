"""Shared Qt controls and worker boundaries."""

from threading import Event

from PySide6 import QtCore as C
from PySide6 import QtGui as G
from PySide6 import QtWidgets as W

from .domain import RUN_NAME_LIMIT

STYLE = """
QWidget {
    color:#183448;
    font-family:"Apple SD Gothic Neo", "Malgun Gothic", "Noto Sans CJK KR";
    font-size:14px;
}
QMainWindow, QDialog {background:#f1f5f8;}
QLabel, QCheckBox, QScrollArea {background:transparent;}
QLabel#heading {color:#102d42;font-size:22px;font-weight:700;}
QLabel#sub {color:#405c70;}
QLabel#readout {color:#26495e;font-size:15px;}
QLabel#metric {color:#006f62;font-size:18px;font-weight:700;}
QLabel#display {background:#e7f6f1;border-radius:6px;}
QFrame#panel {background:white;border:1px solid #cedde6;border-radius:10px;}

QFrame#nav, QFrame#nav QLabel {background:#122d40;color:white;font-weight:700;font-size:20px;}
QFrame#nav QPushButton {
    background:#122d40;color:#c9dae4;border:0;border-radius:0px;
    padding:13px 16px;border-bottom:3px solid #122d40;font-size:15px;
}
QFrame#nav QPushButton:hover {background:#203e51;color:white;}
QFrame#nav QPushButton:focus {color:white;}
QFrame#nav QPushButton:checked {background:#1f4354;border-color:#67d9c2;color:white;font-weight:700;}
QFrame#nav QLabel#badge {color:#a4efdf;font-size:14px;}

QPushButton {
    background:white;border:1px solid #b8cdd9;border-radius:6px;
    padding:5px 11px;font-weight:600;
}
QPushButton:hover {background:#edf8f6;border-color:#76aea8;color:#005d54;}
QPushButton:pressed {background:#d8f0eb;}
QPushButton#main {color:white;background:#00796b;border-color:#00796b;}
QPushButton#main:hover {background:#00695d;border-color:#00695d;}
QPushButton#main:pressed {background:#00574d;}
QPushButton#danger {color:#a32d33;border-color:#e4b5b7;}
QPushButton#danger:hover {background:#fff1f1;border-color:#bd545a;}
QPushButton#danger:pressed {background:#ffe3e5;}
QPushButton#dangerConfirm {color:white;background:#b32331;border-color:#b32331;}
QPushButton#dangerConfirm:hover {background:#971a26;border-color:#971a26;}
QPushButton#dangerConfirm:pressed {background:#831721;}
QPushButton:focus, QPushButton#main:focus, QPushButton#danger:focus,
QPushButton#dangerConfirm:focus {border-color:#1268ac;}
QPushButton:disabled, QPushButton#main:disabled,
QPushButton#danger:disabled, QPushButton#dangerConfirm:disabled {
    background:#edf2f5;color:#667e8d;border-color:#dae4eb;
}
QCheckBox {spacing:6px;}
QCheckBox::indicator:unchecked {
    width:14px;height:14px;border:1px solid #728c9e;border-radius:3px;background:white;
}
QCheckBox::indicator:unchecked:hover {border-color:#00796b;background:#e3f6f2;}
QCheckBox::indicator:unchecked:focus {border-color:#1268ac;}
QCheckBox:checked {color:#00665b;font-weight:600;}
QCheckBox:disabled {color:#637987;}
QCheckBox::indicator:unchecked:disabled {background:#edf2f5;border-color:#c7d5dd;}

QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox, QTextEdit, QTreeWidget {
    background:white;border:1px solid #bdcfda;border-radius:5px;
    padding:4px 6px;selection-background-color:#00796b;selection-color:white;
}
QComboBox, QSpinBox, QDoubleSpinBox {background:transparent;}
QTreeWidget QComboBox {min-width:86px;padding:2px 4px;}
QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus, QSpinBox:focus,
QTextEdit:focus, QTreeWidget:focus {border-color:#1268ac;}
QLineEdit:disabled, QComboBox:disabled, QDoubleSpinBox:disabled, QSpinBox:disabled {
    color:#637987;border-color:#dce5eb;
}
QLineEdit:disabled {background:#f5f8fa;}
QAbstractItemView {
    background:white;alternate-background-color:#f2f6f9;
    selection-color:white;selection-background-color:#007268;
}
QTreeWidget {padding:2px;}
QTreeWidget::item {padding:3px 2px;}
QTreeWidget::item:hover:!selected {background:#e6f5f3;}
QTreeWidget::item:disabled {color:#637987;}
QHeaderView::section {background:#e7eff4;color:#28485d;font-weight:600;border:none;padding:7px 4px;}
QScrollArea {border:none;}
QScrollArea .QWidget {background:transparent;}
QFrame#panel QProgressBar {border:none;border-radius:4px;background:#dfe9ee;}
QProgressBar::chunk {border-radius:4px;background:#00796b;}
QTreeWidget QScrollBar:vertical {width:13px;background:#f4f7f9;}
QTreeWidget QScrollBar::handle:vertical {
    background:#91a9b8;border-radius:4px;min-height:26px;margin:2px;
}
QTreeWidget QScrollBar::handle:vertical:hover {background:#5e7c8e;}
QTreeWidget QScrollBar::add-line:vertical,QTreeWidget QScrollBar::sub-line:vertical {height:0;}
QTreeWidget QScrollBar::add-page:vertical,QTreeWidget QScrollBar::sub-page:vertical {background:transparent;}
QScrollBar#timeBar:horizontal {height:16px;background:#dfe9ee;border-radius:8px;}
QScrollBar#timeBar::handle:horizontal {background:#00796b;min-width:22px;border-radius:8px;}
QScrollBar#timeBar::handle:horizontal:hover {background:#005d53;}
QScrollBar#timeBar::handle:horizontal:disabled {background:#bccdd7;}
QScrollBar#timeBar::add-line:horizontal,QScrollBar#timeBar::sub-line:horizontal {width:0;}
QScrollBar#timeBar::add-page:horizontal,QScrollBar#timeBar::sub-page:horizontal {background:transparent;}
QSlider::groove:horizontal {height:5px;background:#d6e2e9;border-radius:2px;}
QSlider::sub-page:horizontal {background:#00796b;border-radius:2px;}
QSlider::handle:horizontal {width:15px;margin:-5px 0;background:#00796b;border-radius:7px;}
QStatusBar {background:#e1ebf1;color:#304f61;}
QStatusBar QPushButton {padding:4px 11px;}
QToolTip {background:#19394d;color:white;border:none;padding:6px;}
"""


def run_label(run):
    """Keep the short ID visible even for duplicate or very long display names."""
    name = run.name if len(run.name) <= 22 else run.name[:21] + "…"
    return f"{name}  ·  {run.run_id[:8]}" if name else run.run_id[:8]


class RunNameEdit(W.QLineEdit):
    """Keep the visible IME composition when a button takes focus or starts a run."""

    def __init__(self, name=""):
        super().__init__(name)
        self.setAccessibleName("회차 이름")
        self.setMaxLength(RUN_NAME_LIMIT)
        self.setClearButtonEnabled(True)
        self._preedit = ""
        self.textChanged.connect(self._forget_composition)

    def _forget_composition(self):
        self._preedit = ""

    def inputMethodEvent(self, event):
        # A single event can commit one syllable and start composing the next.
        super().inputMethodEvent(event)
        self._preedit = event.preeditString()

    def committed_text(self):
        if self._preedit and G.QGuiApplication.focusObject() is self:
            G.QGuiApplication.inputMethod().commit()
        if self._preedit:
            # Some platforms already moved focus without sending the final commit.
            # Let Qt insert at the composition position, including selection edits.
            event = G.QInputMethodEvent()
            event.setCommitString(self._preedit)
            self.inputMethodEvent(event)
        return self.text()

    def focusOutEvent(self, event):
        if event.reason() != C.Qt.PopupFocusReason:
            self.committed_text()
        super().focusOutEvent(event)

    def clear(self):
        # A preedit-only field has no committed text, so textChanged may not fire.
        self._forget_composition()
        super().clear()


def label(text="", name="sub"):
    w = W.QLabel(text)
    w.setObjectName(name)
    w.setTextFormat(C.Qt.PlainText)
    w.setTextInteractionFlags(C.Qt.TextSelectableByMouse)
    return w


def button(text, slot, primary=False):
    w = W.QPushButton(text)
    w.clicked.connect(lambda checked=False: slot())
    if primary:
        w.setObjectName("main")
    return w


def layout(horizontal, *items):
    box = W.QHBoxLayout() if horizontal else W.QVBoxLayout()
    box.setSpacing(10)
    box.setContentsMargins(0, 0, 0, 0)
    for item in items:
        if item is None:
            box.addStretch()
        elif isinstance(item, W.QLayout):
            box.addLayout(item)
        else:
            box.addWidget(item)
    return box


def row(*items):
    return layout(True, *items)


def col(*items):
    return layout(False, *items)


def panel(*items, name="panel", horizontal=False, padding=16):
    frame = W.QFrame()
    frame.setObjectName(name)
    box = layout(horizontal, *items)
    box.setContentsMargins(padding, padding, padding, padding)
    frame.setLayout(box)
    return frame


def spin(low=0, high=9999, decimals=3, suffix=""):
    w = W.QDoubleSpinBox()
    w.setDecimals(decimals)
    w.setRange(low, high)
    w.setSuffix(suffix)
    w.setSingleStep(0.01)
    w.setKeyboardTracking(False)
    return w


def tree(headings):
    w = W.QTreeWidget()
    w.setHeaderLabels(headings)
    w.setRootIsDecorated(False)
    w.header().setSectionResizeMode(W.QHeaderView.ResizeToContents)
    return w


def pixmap(array):
    image = G.QImage(
        array.data, array.shape[1], array.shape[0], array.strides[0], G.QImage.Format_RGB888
    )
    return G.QPixmap.fromImage(image.copy())


class FrameView(W.QLabel):
    chosen = C.Signal(str, list)

    def __init__(self):
        super().__init__("MOV 또는 MP4를 연결하세요")
        self.setAlignment(C.Qt.AlignCenter)
        self.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
        self.setMinimumSize(240, 230)
        self.image = None
        self.mode = None
        self.coords = []
        self.rois = {}

    def show_image(self, image):
        self.image = pixmap(image) if image is not None else None
        self.repaint_frame()

    def repaint_frame(self):
        if self.image is None:
            self.setText("MOV 또는 MP4를 연결하세요")
            return
        picture = self.image.scaled(self.size(), C.Qt.KeepAspectRatio, C.Qt.SmoothTransformation)
        self.scale = picture.width() / self.image.width()
        painter = G.QPainter(picture)
        for name, points in self.rois.items():
            if not points:
                continue
            painter.setPen(G.QPen(G.QColor("#ffb731" if name == "led" else "#228bff"), 2))
            pts = [C.QPointF(x * self.scale, y * self.scale) for x, y in points]
            if name == "led":
                painter.drawRect(C.QRectF(*pts).normalized())
            else:
                painter.drawPolygon(G.QPolygonF(pts))
        painter.setPen(G.QPen(G.QColor("#ea4f34"), 6))
        for x, y in self.coords:
            painter.drawPoint(C.QPointF(x * self.scale, y * self.scale))
        painter.end()
        self.setPixmap(picture)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.image is not None:
            self.repaint_frame()

    def mousePressEvent(self, event):
        if self.image is None or not self.mode:
            return
        pos = event.position()
        x = round((pos.x() - (self.width() - self.pixmap().width()) / 2) / self.scale)
        y = round((pos.y() - (self.height() - self.pixmap().height()) / 2) / self.scale)
        if not (0 <= x < self.image.width() and 0 <= y < self.image.height()):
            return
        self.coords.append([x, y])
        if len(self.coords) == (2 if self.mode == "led" else 4):
            self.rois[self.mode] = self.coords
            self.chosen.emit(self.mode, self.coords)
            self.coords = []
            self.mode = None
        self.repaint_frame()


class Task(C.QThread):
    progress = C.Signal(object, object)

    def __init__(self, work, done):
        super().__init__()
        self.work, self.done = work, done
        self.stop = Event()
        self.error = None
        self.result = None

    def run(self):
        try:
            self.result = self.work(self.progress.emit, self.stop.is_set)
        except Exception as exc:  # noqa: BLE001 - report worker errors on the GUI thread
            self.error = str(exc) or type(exc).__name__
