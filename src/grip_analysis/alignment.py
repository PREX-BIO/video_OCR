"""Map presentation timestamps to real board timestamps, never nominal indices."""

from bisect import bisect_left, bisect_right
from math import isfinite
from statistics import median

from .domain import Pair
from .protocol import ADC_MAX

WINDOW_MS = 50
MAX_SPAN = 40


def board_time(run, sync, seconds):
    if not sync.aligned(run) or not isfinite(seconds):
        return None, None
    led = (seconds - sync.t_on) / (sync.t_off - sync.t_on) * run.led_us / 1000
    return led, led - (sync.lag_ms or 0)


def window(times, samples, ms, width=WINDOW_MS):
    lo = bisect_left(times, (ms - width) * 1000 - 1e-6)
    hi = bisect_right(times, (ms + width) * 1000 + 1e-6)
    return [s.adc for s in samples[lo:hi]]


def quality(values):
    reasons = []
    if len(values) < 3:
        reasons.append("표본 부족")
    if values:
        if min(values) <= 0 or max(values) >= ADC_MAX:
            reasons.append("포화")
        if max(values) - min(values) > MAX_SPAN:
            reasons.append("과변동")
        if values[-1] < values[0]:
            reasons.append("하강")
        elif values[-1] == values[0]:
            reasons.append("유지")
    return reasons


def edit_decisions(edits):
    """Replay corrections and approvals, including the state a restore would reveal."""
    decisions = {}
    before_exclusion = {}
    for edit in edits:
        key = edit.reading_id
        if edit.action in ("invalidate", "unapprove"):
            # Keep the correction, but require fresh approval even after undoing an exclusion.
            state = before_exclusion if key in before_exclusion else decisions
            corrected, _ = state.get(key, (None, None))
            state[key] = (corrected, None)
        elif edit.action == "restore":
            if key in before_exclusion:
                decisions[key] = before_exclusion.pop(key)
            else:
                decisions.pop(key, None)
        else:
            if edit.action == "exclude":
                before_exclusion.setdefault(key, decisions.get(key, (None, None)))
            else:
                before_exclusion.pop(key, None)
            old = decisions.get(key, (None, False))[0]
            decisions[key] = (
                edit.kg if edit.action == "correct" else old,
                edit.action != "exclude",
            )
    return decisions, before_exclusion


def match(run, samples, analysis):
    sync = analysis.sync
    times = [s.elapsed_us for s in samples]
    decisions, _ = edit_decisions(analysis.edits)
    aligned = sync.aligned(run)
    result = []
    highest = 0
    previous_id = -1
    for r in sorted(analysis.readings, key=lambda r: r.t_read):
        if r.frame <= previous_id:
            raise ValueError("판독 프레임 중복 또는 순서 오류")
        previous_id = r.frame
        corrected, decision = decisions.get(r.reading_id, (None, None))
        kg = corrected if corrected is not None else r.kg
        approved = bool(
            decision and kg is not None and isfinite(kg) and kg >= 0 and r.source == "lcd"
        )
        led, adc_ms = board_time(run, sync, r.t_read)
        in_range = (
            adc_ms is not None
            and 0 <= led <= run.led_us / 1000
            and 0 <= adc_ms <= run.led_us / 1000
        )
        eligible = not aligned or in_range
        peak = approved and eligible and kg > highest
        reasons = []
        if peak:
            highest = kg
        elif approved and eligible:
            reasons.append("유지·감소")
        elif decision is False:
            reasons.append("사용자 제외")
        elif not approved:
            reasons.append(r.warning or "승인 대기")
        values = []
        if adc_ms is None or not times:
            reasons.append("동기화 없음")
        else:
            if sync.lag_ms is None:
                reasons.append("지연 미확정")
            if not in_range:
                reasons.append("범위 밖")
            else:
                values = window(times, samples, adc_ms)
                reasons.extend(quality(values))
        if run.status == "review":
            reasons.append("보드 지연 검토")
        adc = median(values) if values else None
        mad = median(abs(v - adc) for v in values) if values else None
        result.append(
            Pair(
                run.run_id,
                r.reading_id,
                r.frame,
                r.t_read,
                sync.lag_ms,
                led,
                adc_ms,
                len(values),
                adc,
                " ".join(map(str, values)),
                mad,
                r.kg,
                corrected,
                kg if approved else None,
                approved,
                peak,
                r.source,
                " / ".join(reasons),
            )
        )
    return result
