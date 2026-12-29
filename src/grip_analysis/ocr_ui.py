"""Read-only inspection of a single LCD frame in alignment and review."""

from dataclasses import replace

from PySide6 import QtCore as C
from PySide6 import QtGui as G
from PySide6 import QtWidgets as W

from . import video
from .domain import record_for
from .widgets import button, col, label, panel, pixmap, row

LIGHT_MODES = {"auto": "자동 감지", "on": "ON 강제", "off": "OFF 강제"}
ROI_MODES = {"auto": "자동 검출 및 추적", "manual": "수동 지정 및 추적", "fixed": "고정 ROI"}
STATES = {"BACKLIGHT_ON": "켜짐", "BACKLIGHT_OFF": "꺼짐", "TRANSITION": "전환 중"}
SOURCES = {"auto": "자동 추적", "manual": "수동 추적", "fixed": "고정 ROI"}


def percent(value):
    return "—" if value is None else f"{value:.0%}"


def status(record, cfg):
    if not record or "backlight" not in record:
        return "백라이트·추적 정보 없음"
    light = STATES.get(record["backlight"], "미확인")
    source = SOURCES.get(record.get("roi_source"), "위치 미확인")
    if record.get("grid_refined"):
        source += " · 획 정렬"
    if record.get("roi_source") == "fixed":
        source = ("수동 " if cfg.lcd else "자동 ") + source
        return f"백라이트 {light}   ·   {source} · 추적 안 함"
    return f"백라이트 {light}   ·   {source} {percent(record.get('tracking_confidence'))}"


def warning_text(record):
    warnings = [record.get("warning"), *record.get("flags", [])]
    return "  ·  ".join(dict.fromkeys(filter(None, warnings)))


def show_status(widget, record, cfg):
    widget.setText(status(record, cfg))
    warning = warning_text(record) if record else ""
    widget.setStyleSheet("color:#a35310" if warning else "")
    widget.setToolTip(warning)


def show_details(main, index, draft=None):
    movie = main.movie
    cfg = replace(draft or main.analysis.sync)
    saved = record_for(main.analysis.frames, index) if draft is None else None

    def display(data):
        dialog = OcrDialog(main, index, cfg, data, preview=saved is None)
        dialog.open()

    if movie is None:
        if saved:
            display({"record": saved})
        return
    main.busy(
        "LCD 전처리 이미지 준비 중",
        lambda *_: video.diagnostics(movie, cfg, index, saved),
        display,
        cancellable=False,
    )


def digit_table(parent, record, digits):
    def value(key, index):
        items = record.get(key, [])
        return items[index] if index < len(items) else None

    headers = [
        "자리",
        "숫자",
        "신뢰도",
        "상단",
        "우상",
        "우하",
        "하단",
        "좌하",
        "좌상",
        "중앙",
        "소수점",
        "색 비중",
    ]
    table = W.QTableWidget(digits, len(headers), parent)
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
    table.setSelectionMode(W.QAbstractItemView.NoSelection)
    table.setFocusPolicy(C.Qt.NoFocus)
    table.setFrameShape(W.QFrame.NoFrame)
    table.setShowGrid(False)
    table.ensurePolished()
    table.verticalHeader().hide()
    table.verticalHeader().setDefaultSectionSize(25)
    table.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
    table.horizontalHeader().setSectionResizeMode(0, W.QHeaderView.ResizeToContents)
    table.setFixedHeight(
        table.horizontalHeader().sizeHint().height() + table.verticalHeader().length()
    )
    text = (record.get("text") or "").replace(".", "").rjust(digits)
    positions = ["십의 자리", "일의 자리", "소수 첫째", "소수 둘째"][-digits:]
    for i, position in enumerate(positions):
        scores = value("segments", i) or []
        digit = text[i].strip() or ("공백" if text.strip() else "—")
        cells = [position, digit, percent(value("digit_confidences", i))]
        cells += [f"{scores[j]:.2f}" if j < len(scores) else "—" for j in range(7)]
        cells += [percent(value("dots", i)), percent(value("color_weights", i))]
        for col_index, cell in enumerate(cells):
            item = W.QTableWidgetItem(cell)
            item.setTextAlignment(C.Qt.AlignCenter)
            if 3 <= col_index < 3 + len(scores) and "backlight" in record:
                score = scores[col_index - 3]
                item.setBackground(G.QColor(0, 140, 117, round(75 * score)))
            table.setItem(i, col_index, item)
    return table


class OcrDialog(W.QDialog):
    def __init__(self, parent, index, cfg, data, preview=False):
        super().__init__(parent)
        self.setAttribute(C.Qt.WA_DeleteOnClose)
        self.setWindowTitle(f"LCD 고급 분석 · F{index:03d}")
        record = data["record"]
        result = f"{record['kg']:.2f} kg" if record.get("kg") is not None else "미확정"
        self.result = label(f"최종 OCR   {result}", "metric")
        self.state = label(status(record, cfg), "readout")
        mode = {"on": "ON", "off": "OFF", "dual": "ON + OFF"}.get(record.get("used_mode"), "—")
        source = "단일 프레임 미리보기" if preview else "저장된 판독"
        sec = record.get("seconds")
        stamp = f"F{index:03d}" + (f"   {sec:.4f} 초" if sec is not None else "")
        self.warning = label(warning_text(record))
        self.warning.setWordWrap(True)
        self.warning.setVisible(bool(self.warning.text()))
        self.warning.setStyleSheet("color:#a35310")
        comparisons = []
        if record.get("stroke_calibrated"):
            comparisons.append("영상 내 획별 대비 보정")
        if "brightness_text" in record:
            value = record["brightness_text"]
            comparisons.append(f"밝기 단독 OCR   {value + ' kg' if value else '미확정'}")
        for name, (value, confidence) in record.get("alternatives", {}).items():
            reading = value + " kg" if value else "미확정"
            comparisons.append(f"{name.upper()} 전처리   {reading} ({percent(confidence)})")
        comparison = label("     ·     ".join(comparisons))
        comparison.setVisible(bool(comparisons))
        self.images = {}
        self.table = digit_table(self, record, cfg.digits)
        self.setLayout(
            col(
                row(
                    label(stamp, "heading"),
                    label(source),
                    None,
                    self.result,
                    label(f"신뢰도 {percent(record.get('confidence'))}"),
                ),
                row(
                    self.state,
                    None,
                    label(f"백라이트 {LIGHT_MODES[cfg.backlight_mode]}   ·   적용한 전처리 {mode}"),
                ),
                comparison,
                self.warning,
                self.image_grid(data),
                self.table,
                row(
                    label(
                        "획 활성도   0 꺼짐 ~ 1 켜짐   ·   색 비중은 자리별 색상 대비 가중치의 평균입니다."
                        if "backlight" in record
                        else "이전 버전의 획 대비 기록입니다. 저장되지 않은 항목은 — 로 표시합니다."
                    ),
                    None,
                    button("닫기", self.accept, True),
                ),
            )
        )
        self.layout().setContentsMargins(16, 14, 16, 14)
        self.setMinimumWidth(820)

    def image_grid(self, data):
        if "original" not in data:
            return label("원본 영상을 연결하면 전처리 이미지를 볼 수 있습니다.")
        grid = W.QGridLayout()
        for i, (key, title) in enumerate(
            (
                ("original", "원본 LCD"),
                ("rectified", "위치·원근 보정"),
                ("brightness", "국소 밝기 대비  ·  진단용 시각화"),
                ("color", "국소 색상 차이  ·  진단용 시각화"),
            )
        ):
            image = label("영역 미검출", "display")
            image.setFixedHeight(118)
            image.setAlignment(C.Qt.AlignCenter)
            if data.get(key) is not None:
                image.setPixmap(
                    pixmap(data[key]).scaled(
                        370, 118, C.Qt.KeepAspectRatio, C.Qt.SmoothTransformation
                    )
                )
            self.images[key] = image
            grid.addWidget(panel(label(title), image, padding=8), i // 2, i % 2)
        return grid
