"""Approve LCD changes supported by independent observations in the LED interval."""

from math import isfinite

from .alignment import edit_decisions, match
from .ocr import DEFAULT_PERIOD, valid_display
from .temporal import FADE_WARNING

# These cues describe neighbouring *frames*. Check decreases again on settled
# readings and require direct evidence even when the decoder filled a weak frame.
_GLARE = "반사광·가림 주의"
_RECHECK = {"최대값 유지 중 감소", "인접 두 프레임으로 확인", "인접 프레임 일치", _GLARE}
_TRANSITION = "숫자 전환·잔상 의심"


def _tentative_sides(reading, frames, sync, period):
    """Require the same tentative pattern on both sides of an isolated clear glyph."""
    for step in (-1, 1):
        side = frames.get(reading.frame + step, {})
        t = side.get("seconds")
        if (
            t is None
            or side.get("margin")
            or not sync.t_on <= t < sync.t_off
            or not 0 < (t - reading.t_read) * step < 0.4 * period
            or not side.get("tracking_confidence", 0) >= 0.5
            or side.get("raw_warning") != "숫자 획 불명확"
            or side.get("tentative") != reading.text
            or side.get("brightness_text") not in ("", reading.text)
            or side.get("flags")
        ):
            return False
    return True


def _only_overlaps(reading, frames, sync, period):
    """A falling raw frame can itself be a documented overlap of two glyphs."""
    number = reading.frame + 1
    seen = False
    while frame := frames.get(number):
        t = frame.get("seconds")
        if t is None or frame.get("margin") or t >= min(sync.t_off, reading.t_read + period):
            break
        if frame.get("kg") is not None and frame["kg"] < reading.kg:
            if "인접 획 중첩으로 8 잔상 의심" not in frame.get("flags", []):
                return False
            seen = True
        number += 1
    return seen


def _evidence(reading, frames, sync, bracketed):
    text = reading.text
    if not valid_display(text) or float(text) != reading.kg:
        return "표시값 미확정"
    if reading.warning == FADE_WARNING:
        return FADE_WARNING
    first = frames.get(reading.frame)
    if not first or first.get("seconds") != reading.t_read or first.get("text") != text:
        return "원본 프레임 대조 필요"
    if not first.get("tracking_confidence", 0) >= 0.5:
        return "LCD 추적 신뢰도 낮음"
    period = sync.period or DEFAULT_PERIOD
    off_grid = reading.warning == "잔상·다음 프레임 확인 필요"
    both_sides = off_grid and bracketed and _tentative_sides(reading, frames, sync, period)
    if (
        reading.warning
        and not off_grid
        and not (
            bracketed
            and reading.warning == "잔상 의심"
            and _only_overlaps(reading, frames, sync, period)
        )
    ):
        return reading.warning
    # candidates() reports the first frame of a plateau. Count only the ensuing
    # uninterrupted run within one refresh, using source PTS even for trimmed clips.
    previous = None
    scores = []
    glare = False
    agreed = False
    strong_matches = 0
    number = reading.frame
    while frame := frames.get(number):
        t = frame.get("seconds")
        if (
            t is None
            or frame.get("margin")
            or not reading.t_read <= t < min(sync.t_off, reading.t_read + period)
            or (previous is not None and not 0 < t - previous < 0.7 * period)
            or frame.get("text") != text
            or frame.get("warning")
            or not frame.get("tracking_confidence", 0) >= 0.5
        ):
            break
        flags = frame.get("flags", [])
        for flag in flags:
            if flag not in _RECHECK and not (both_sides and flag == _TRANSITION):
                return flag
        glare |= _GLARE in flags
        if frame.get("raw_text") == text and not frame.get("raw_warning"):
            score = frame.get("confidence", 0)
            if not 0.14 <= score <= 1:
                break
            scores.append(score)
            light = frame.get("brightness_text")
            if light and light != text:
                return "밝기·색상 판독 불일치"
            agreed |= light == text
            if light == text and score >= 0.6:
                strong_matches += 1
        elif frame.get("raw_text") or number != reading.frame:
            break
        # An inferred first frame is never counted as a second vote.
        previous = t
        number += 1

    # A clipped first cycle can miss the fitted refresh grid, yet start on a
    # long clean plateau. Require repeated independent dual-channel agreement.
    if off_grid and not both_sides and strong_matches < 4:
        return reading.warning
    if len(scores) < (1 if both_sides else 2):
        return "연속 원본 판독 부족"
    # Match the decoder's 0.35 threshold for resolving a tentative glyph.
    if max(scores) < 0.35:
        return "숫자 판독 신뢰도 낮음"
    if glare and (len(scores) < 3 or max(scores) < 0.4):
        return "반사광 구간 · 추가 확인 필요"
    if not agreed and sum(score >= 0.6 for score in scores) < 4:
        return "밝기 판독으로 교차 확인 불가"
    return ""


def _pending(run, samples, analysis, protected=()):
    if not run or run.readonly or run.status == "video_only" or not analysis.sync.aligned(run):
        return {}
    decisions, _ = edit_decisions(analysis.edits)
    automated = {e.reading_id for e in analysis.edits if e.action == "auto_approve"}
    touched = set(protected)
    for edit in analysis.edits:
        if edit.reading_id not in automated or edit.action not in {"auto_approve", "invalidate"}:
            touched.add(edit.reading_id)
    frames = {f["frame"]: f for f in analysis.frames if "frame" in f}
    readings = {r.reading_id: r for r in analysis.readings}
    pairs = [
        p
        for p in match(run, samples, analysis)
        if p.source == "lcd"
        and p.adc is not None
        and p.t_read < analysis.sync.t_off
        and not frames.get(p.frame, {}).get("margin")
        and decisions.get(p.reading_id, (None, None))[1] is not False
    ]
    pending = {}
    # A transient peak can have several identical OCR frames. Check the next
    # display change too. Never let an unresolved spike suppress later peaks.
    highest = None
    # Skip unreadable refreshes when finding the next numerical value.
    following_values = {}
    next_value = (None, False)
    for pair in reversed(pairs):
        following_values[pair.reading_id] = next_value
        value = pair.approved_kg if pair.approved else pair.display_kg
        if value is not None and isfinite(value):
            # An unconfirmed projection can raise a spike warning, but cannot
            # supply the rising context needed to approve an ambiguous neighbour.
            next_value = value, pair.approved or readings[pair.reading_id].warning != FADE_WARNING
    for pair in pairs:
        key = pair.reading_id
        if pair.approved:
            highest = max(highest or 0, pair.approved_kg)
            continue
        reading = readings[key]
        kg = reading.kg
        if key in touched:
            pending[key] = reading.warning or "이전 편집 이력 확인"
            continue
        if kg is None or not isfinite(kg):
            pending[key] = reading.warning or "표시값 미확정"
            continue
        following, can_bracket = following_values[key]
        bracketed = can_bracket and highest is not None and highest < kg < following
        reason = _evidence(reading, frames, analysis.sync, bracketed)
        if not reason:
            if highest is not None and kg < highest:
                reason = "최대값 유지 중 감소"
            elif following is not None and kg > following:
                reason = "다음 표시값보다 높음 · 잔상 확인"
            else:
                highest = kg
        pending[key] = reason
    return pending


def auto_review(run, samples, analysis, *, protected=()) -> dict[str, str]:
    """Append automatic decisions, returning the remaining in-range LCD readings."""
    pending = _pending(run, samples, analysis, protected)
    for key, reason in pending.items():
        if not reason:
            analysis.change(key, "auto_approve")
    return {key: reason for key, reason in pending.items() if reason}


def review_queue(run, samples, analysis) -> dict[str, str]:
    """Show unresolved in-range readings, including those from older revisions."""
    return {key: reason or "승인 대기" for key, reason in _pending(run, samples, analysis).items()}
