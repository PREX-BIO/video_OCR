"""Approval labels shared by the overview and the selected reading."""

from .alignment import edit_decisions
from .domain import record_for


def statuses(run, analysis, pairs, pending) -> list[str]:
    """Keep the same order as the plotted pairs, including non-peak approvals."""
    _, excluded = edit_decisions(analysis.edits)
    # A restore can re-expose a previously approved reading. The last grant
    # tells us its origin, while pair.approved decides whether it still holds.
    grants = {
        edit.reading_id: edit.action
        for edit in analysis.edits
        if edit.action in ("approve", "auto_approve", "correct")
    }
    standalone = run is not None and run.status == "video_only"
    aligned = run is not None and analysis.sync.aligned(run)

    def label(pair):
        key = pair.reading_id
        if key in excluded:
            return "제외"
        if pair.approved:
            if pair.corrected_kg is not None:
                return "수정 승인"
            return "자동 승인" if grants.get(key) == "auto_approve" else "승인"
        if standalone or key in pending:
            return "확인 필요"
        if not aligned:
            return "정렬 대기"
        frame = record_for(analysis.frames, pair.frame)
        if (
            pair.adc is None
            or pair.source != "lcd"
            or pair.t_read >= analysis.sync.t_off
            or (frame and frame.get("margin"))
        ):
            return "범위 밖"
        return "확인 필요"

    return [label(pair) for pair in pairs]
