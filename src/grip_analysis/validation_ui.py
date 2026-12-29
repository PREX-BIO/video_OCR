"""Read-only cross-validation report for a saved batch model."""

from PySide6 import QtCore as C
from PySide6 import QtGui as G
from PySide6 import QtWidgets as W

from .preview import MODEL_NAMES
from .widgets import button, col, label, panel, row, tree

SCHEMES = {"loto": "회차별", "lopo": "사람별"}
METRICS = ["MAE", "RMSE", "최대 오차", "R²", "±0.5 kgf", "±1 kgf", "평가점 / 전체"]
DESCRIPTIONS = [
    "평균 절대오차",
    "평균 제곱근 오차",
    "최대 절대오차",
    "ADC에서 추정한 힘의 결정계수입니다. 실제 힘이 모두 같으면 계산하지 않습니다.",
    "절대오차가 0.5 kgf 이하인 평가점 비율",
    "절대오차가 1 kgf 이하인 평가점 비율",
    "예측할 수 있었던 점의 수와 전체 검증점 대비 비율",
]


def _table(headings):
    table = tree(headings)
    table.setAlternatingRowColors(True)
    table.setUniformRowHeights(True)
    table.setSelectionMode(W.QAbstractItemView.SingleSelection)
    table.setStyleSheet("QTreeWidget {alternate-background-color:#f2f6f9;}")
    table.header().setMinimumSectionSize(84)
    return table


def _score_row(table, group, method, score, status):
    def number(key, spec=".3f"):
        value = score[key]
        return format(value, spec) if value is not None else "—"

    item = W.QTreeWidgetItem(
        [
            group,
            method,
            number("mae"),
            number("rmse"),
            number("max"),
            number("r2"),
            number("within_05", ".1%"),
            number("within_1", ".1%"),
            f"{score['evaluated']:,} / {score['total']:,}  ({score['coverage']:.1%})",
            status,
        ]
    )
    for i in range(2, 9):
        item.setTextAlignment(i, C.Qt.AlignCenter)
    item.setToolTip(9, status)
    if status:
        item.setForeground(9, G.QColor("#a35310"))
    table.addTopLevelItem(item)
    return item


class ValidationDialog(W.QDialog):
    def __init__(self, parent, metrics, manifest, candidates):
        super().__init__(parent)
        self.setAttribute(C.Qt.WA_DeleteOnClose)
        self.setWindowTitle("교차검증 결과")
        self.resize(1040, 700)
        self.groups = manifest["groups"]
        self.people = manifest["people"]
        self.reports = metrics["cross_validation"]
        self.summary = _table(["검증", "모델", *METRICS, "선정 결과"])
        self.summary.setAccessibleName("교차검증 모델 비교")
        self.details = _table(["검증 대상", "학습 / 검증", *METRICS, "참고"])
        self.details.setAccessibleName("검증 대상별 결과")
        for table in (self.summary, self.details):
            for i, text in enumerate(DESCRIPTIONS, 2):
                table.headerItem().setTextAlignment(i, C.Qt.AlignCenter)
                table.headerItem().setToolTip(i, text)
        self.summary.headerItem().setToolTip(
            9,
            "모든 분할과 전체 학습에 성공하고 같은 점을 평가한 모델 중 MAE가 가장 낮은 방식을 고릅니다.",
        )
        self.inputs = _table(["회차", "측정자", "분석 버전", "사용점", "표시 지연", "학습 여부"])
        self.inputs.setAccessibleName("학습 회차와 보류 사유")
        self.tabs = W.QTabWidget()
        self.tabs.addTab(self.details, "검증 상세")
        self.tabs.addTab(
            self.inputs, f"사용 {len(self.groups)}회  ·  보류 {len(manifest['skipped'])}회"
        )
        self.tabs.setStyleSheet(
            "QTabWidget::pane {border:0;}"
            "QTabBar::tab {padding:7px 14px;color:#405c70;background:#e7eff4;}"
            "QTabBar::tab:selected {background:#1f4354;color:white;}"
        )
        self._show_inputs(manifest["skipped"])
        selected = metrics["criterion"], metrics["winner"]
        selection = f"{SCHEMES[selected[0]]} MAE 기준   ·   {MODEL_NAMES[selected[1]]} 선택"
        assumed = len(metrics["assumed_zero_lag"])
        caption = f"선택한 모델은 검증 후 전체 {len(self.groups)}회로 다시 학습했습니다."
        if assumed:
            caption += f"  표시 지연 미확정 {assumed}회는 0 ms로 가정했습니다."
        self.formula = label()
        self.formula.setWordWrap(True)
        if log := candidates.get("log"):
            b, c = log["b"], log["c"]
            self.formula.setText(
                f"전체 회차 로그식     ADC = {b:.7g} × ln(1 + kgf / {c:.7g})"
                f"       kgf = {c:.7g} × (exp(ADC / {b:.7g}) − 1)"
            )
        else:
            reason = metrics["fit_failures"].get("log", "계수 산출 불가")
            self.formula.setText(f"전체 회차 로그식 미산출  ·  {reason}")

        first = None
        for scheme, title in SCHEMES.items():
            report = self.reports[scheme]
            if not report["folds"]:
                continue
            for kind, score in report["scores"].items():
                chosen = selected == (scheme, kind)
                best = report["best"] == kind
                failures = sum(kind in fold["failures"] for fold in report["folds"])
                status = ""
                if best:
                    status = "최저 MAE · 선택" if chosen else "최저 MAE"
                elif failures:
                    status = f"학습 실패 {failures}회"
                elif kind not in candidates:
                    status = "전체 학습 실패"
                elif not score["evaluated"]:
                    status = "평가점 없음"
                elif score["evaluated"] < report["scores"]["isotonic"]["evaluated"]:
                    status = "일부 예측 실패"
                item = _score_row(
                    self.summary, f"{title} {scheme.upper()}", MODEL_NAMES[kind], score, status
                )
                item.setData(0, C.Qt.UserRole, (scheme, kind))
                if best:
                    item.setForeground(9, G.QColor("#006f62"))
                    font = item.font(2)
                    font.setBold(True)
                    item.setFont(2, font)
                if chosen:
                    first = item
        reason = self.reports["lopo"].get("reason")
        self.notice = label(f"사람별 검증 보류  ·  {reason}" if reason else "")
        self.notice.setVisible(bool(reason))
        self.notice.setStyleSheet("color:#a35310;")
        self.summary.currentItemChanged.connect(self._show_folds)
        self.summary.itemClicked.connect(lambda *_: self.tabs.setCurrentIndex(0))
        self.summary.setCurrentItem(first)
        note = label(
            "한 회차 또는 한 사람의 모든 회차를 학습에서 빼고 예측했습니다. "
            "각 검증에서 학습 ADC 범위 안의 평가점만 모아 오차와 허용 범위 내 비율을 계산했습니다."
        )
        note.setWordWrap(True)
        footer = row(self.formula, button("닫기", self.accept))
        footer.setStretch(0, 1)
        body = col(
            row(label("교차검증 결과", "heading"), None, label(selection, "metric")),
            label(caption),
            panel(
                row(
                    label("모델 비교  ·  오차 단위 kgf", "readout"),
                    None,
                    label("행을 선택하면 아래에 검증 대상별 결과가 표시됩니다."),
                ),
                self.summary,
                self.notice,
                note,
                padding=12,
            ),
            self.tabs,
            footer,
        )
        body.setContentsMargins(18, 16, 18, 16)
        body.setStretch(3, 1)
        self.setLayout(body)
        self.summary.ensurePolished()
        height = self.summary.header().sizeHint().height()
        height += self.summary.sizeHintForRow(0) * self.summary.topLevelItemCount()
        self.summary.setFixedHeight(height + 10)

    def _name(self, rid):
        name = self.groups[rid]["name"]
        short = name[:14] + "…" if len(name) > 15 else name
        return f"{short} · {rid[:8]}" if name else rid[:8]

    def _show_inputs(self, skipped):
        for rid, group in self.groups.items():
            lag = group["sync"]["lag_ms"]
            item = W.QTreeWidgetItem(
                [
                    self._name(rid),
                    self.people[rid] or "—",
                    group["revision"],
                    str(len(group["points"])),
                    "0 ms 가정" if lag is None else f"{lag:g} ms",
                    "사용",
                ]
            )
            item.setToolTip(0, f"{group['name']}\n{rid}".strip())
            self.inputs.addTopLevelItem(item)
        for rid, reason in skipped.items():
            item = W.QTreeWidgetItem([rid[:8], "—", "—", "—", "—", f"보류 · {reason}"])
            item.setToolTip(0, rid)
            item.setForeground(5, G.QColor("#a35310"))
            self.inputs.addTopLevelItem(item)

    def _show_folds(self, item):
        if not item:
            return
        scheme, kind = item.data(0, C.Qt.UserRole)
        self.details.clear()
        self.tabs.setTabText(0, f"{SCHEMES[scheme]} 상세  ·  {MODEL_NAMES[kind]}")
        self.tabs.setCurrentIndex(0)
        for fold in self.reports[scheme]["folds"]:
            held = fold["test"]
            title = self._name(held[0]) if scheme == "loto" else self.people[held[0]]
            count = f"{len(fold['train'])}회 / {len(held)}회"
            score = fold["scores"][kind]
            status = fold["failures"].get(kind) or ("" if score["evaluated"] else "평가점 없음")
            entry = _score_row(self.details, title, count, score, status)
            entry.setToolTip(0, "\n".join(self._name(rid) for rid in held))
