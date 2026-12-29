"""PTS-based video indexing, tracking, LED boundaries and LCD evidence."""

import itertools
from bisect import bisect_left
from dataclasses import dataclass, replace
from pathlib import Path

import cv2 as cv
import numpy as np

from .alignment import edit_decisions
from .domain import Analysis, Edit, record_for
from .lcd import channels, extract, maps
from .ocr import Observation, candidates, decode_lcd, decode_sequence
from .panel_seed import measurement_panel, refine_panel
from .tracking import Tracker, unlit_panel


def rgb(frame, rotation=0):
    turns = (int(frame.rotation) - rotation) // 90
    return np.ascontiguousarray(np.rot90(frame.to_ndarray(format="rgb24"), turns))


@dataclass
class Movie:
    path: str
    pts: list[int]
    times: list[float]
    first: int = 0
    review: "Movie | None" = None

    @classmethod
    def open(cls, path, cancelled=lambda: False):
        import av

        timestamps, pts = [], []
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_type = "AUTO"
            for f in container.decode(stream):
                if cancelled():
                    raise InterruptedError("영상 열기 중단")
                if f.pts is None or not f.time_base:
                    raise ValueError("영상에 PTS가 없습니다.")
                timestamps.append(f.pts * f.time_base)
                pts.append(f.pts)
        if not pts or any(a >= b for a, b in itertools.pairwise(timestamps)):
            raise ValueError("프레임 시각을 확인할 수 없습니다.")
        return cls(str(Path(path).resolve()), pts, [float(v - timestamps[0]) for v in timestamps])

    def frames(self, rotation=0, start=0, stop=None, *, wanted=None):
        import av

        if self.review:
            lo = max(0, start - self.first)
            hi = min(len(self.pts), stop - self.first) if stop is not None else len(self.pts)
            if lo < hi:
                subset = None if wanted is None else {j - self.first for j in wanted}
                for i, image in self.review.frames(rotation, lo, hi, wanted=subset):
                    yield i + self.first, image
            return
        with av.open(self.path) as container:
            stream = container.streams.video[0]
            if stop is None or stop - start > 20:
                stream.codec_context.thread_type = "AUTO"
            if start:
                container.seek(self.pts[start], stream=stream, backward=True)
            i = start
            for frame in container.decode(stream):
                if i >= len(self.pts) or (stop is not None and i >= stop):
                    break
                if frame.pts < self.pts[i]:
                    continue
                if frame.pts != self.pts[i]:
                    raise ValueError("프레임 탐색 실패 · 영상을 다시 연결하세요.")
                if wanted is None or i in wanted:
                    yield i, rgb(frame, rotation)
                i += 1

    def at(self, index, rotation=0):
        if not self.first <= index < self.first + len(self.pts):
            raise ValueError("저장한 구간 밖의 프레임입니다. 원본 영상을 연결하세요.")
        return next(self.frames(rotation, index, index + 1))[1]


def boundaries(times, levels):
    if len(levels) < 5 or len(levels) != len(times):
        return None, None
    low, high = np.percentile(levels, [2, 98])
    if high - low < 18:
        return None, None
    on = np.array(levels) > (high + low) / 2
    switches = np.flatnonzero(on[1:] != on[:-1]) + 1
    if len(switches) != 2 or on[0] or np.sum(on) < 3:
        return None, None
    if any(abs(levels[i] - levels[i - 1]) < 0.25 * (high - low) for i in switches):
        return None, None
    return tuple(float((times[i - 1] + times[i]) / 2) for i in switches)


def _complete_boundaries(sync, times, levels, led_us):
    """Fill missing LED times only when the resulting interval is plausible."""
    if not sync.led or (sync.t_on is not None and sync.t_off is not None):
        return
    start, end = boundaries(times, levels)
    if start is None or end is None:
        return
    if sync.t_on is not None:
        start = sync.t_on
    if sync.t_off is not None:
        end = sync.t_off
    if not 0 <= start < end:
        return
    # A short reflection can resemble the board's LED in an otherwise dark region.
    if led_us is not None and abs(end - start - led_us / 1e6) > 0.25:
        return
    sync.t_on, sync.t_off = start, end


def warp(image, points, digits):
    dest = np.float32([[0, 0], [digits * 90, 0], [digits * 90, 160], [0, 160]])
    mat = cv.getPerspectiveTransform(np.float32(points), dest)
    return cv.warpPerspective(image, mat, (digits * 90, 160))


def green_panel(image, digits):
    """Locate the backlit display and map the right-aligned digit cells inside its bezel."""
    small = cv.resize(image, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
    r, g, b = cv.split(small)
    mask = ((cv.subtract(g, r) > 35) & (cv.subtract(b, r) > 20) & (g > 100)).astype("uint8")
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv.contourArea, reverse=True):
        if cv.contourArea(contour) < mask.size * 0.002:
            break
        box = cv.minAreaRect(contour)
        pts = cv.boxPoints(box) * 2
        left, right = np.split(pts[np.argsort(pts[:, 0])], 2)
        tl, bl = left[np.argsort(left[:, 1])]
        tr, _br = right[np.argsort(right[:, 1])]
        width, height = np.linalg.norm(tr - tl), np.linalg.norm(bl - tl)
        if 2.1 < width / height < 3.2:

            def pt(x, y, tl=tl, tr=tr, bl=bl):
                return tl + (tr - tl) * x + (bl - tl) * y

            x0 = 0.894 - digits * 0.198
            return np.float32([pt(x0, 0.098), pt(0.894, 0.098), pt(0.894, 0.991), pt(x0, 0.991)])
    return None


def _detect(image, digits):
    points = green_panel(image, digits)
    if points is None:
        return unlit_panel(image, digits)
    # The green mask often cuts into the top bars. In a padded seed crop find
    # their common vertical offset once. Do not re-fit geometry as digits change.
    padded = points.copy()
    vertical = points[[3, 2]] - points[:2]
    padded[:2] -= 0.125 * vertical
    seed = cv.resize(warp(image, padded, digits), (90 * digits, 180))
    light, blue = np.moveaxis(channels(seed[:50]), -1, 0)
    profile = (light - 0.3 * blue).reshape(50, digits, 90)[:, -3:, 39:60].mean(axis=2)
    contrast = np.array(
        [
            (profile[y - 12 : y - 9] + profile[y + 10 : y + 13]).mean(axis=0) / 2
            - profile[y - 5 : y + 6].mean(axis=0)
            for y in range(14, 37)
        ]
    )
    offsets = np.argmax(contrast, axis=0)[contrast.max(axis=0) > 6] + 14 - 28
    if len(offsets) and np.median(offsets) < -3:
        points[:2] += vertical * (np.median(offsets) - 3) / 160
    return points


class _Locator:
    """Keep one reference through illumination switches, including random-access preview."""

    def __init__(self, movie, cfg, *, measured=False):
        self.cfg = cfg
        self.tracker = None
        self.fixed = None
        self.refined = False
        self.confidence = 0.0
        self.measurement_seed = measured and cfg.roi_mode == "auto"
        if cfg.roi_mode == "fixed":
            if cfg.lcd:
                self.fixed = np.float32(cfg.lcd)
            else:
                image = movie.at(cfg.reference, cfg.rotation)
                self.fixed = self._register(image, _detect(image, cfg.digits))
        elif cfg.lcd:
            image = movie.at(cfg.reference, cfg.rotation)
            self.tracker = Tracker(image, self._register(image, cfg.lcd))

    def _register(self, image, points):
        # Keep the user's original quadrilateral in Sync. Only the tracking
        # reference and the effective crop in the frame evidence are refined.
        self.refined = False
        if points is not None and self.cfg.digits == 4:
            corrected = refine_panel(image, points)
            if corrected is not None:
                self.refined = True
                return corrected
        return points

    def locate(self, image):
        self.confidence = 0.0
        if self.cfg.roi_mode == "fixed":
            if self.fixed is not None:
                self.confidence = 1.0
            return self.fixed
        if self.tracker:
            points = self.tracker.locate(image)
            self.confidence = self.tracker.confidence
            if points is not None or self.cfg.roi_mode == "manual":
                return points
        if self.cfg.roi_mode == "manual":
            return None
        points = None
        if self.measurement_seed:
            points = measurement_panel(image, self.cfg.digits)
            self.measurement_seed = False
        if points is None:
            points = self._register(image, _detect(image, self.cfg.digits))
        if points is not None:
            self.tracker = Tracker(image, points)
            self.confidence = self.tracker.confidence
        return points


def _crop(frame, points, digits):
    if points is None:
        return None, "LCD 추적 불가"
    h, w = frame.shape[:2]
    points = np.asarray(points)
    if np.any(points < 0) or np.any(points[:, 0] >= w) or np.any(points[:, 1] >= h):
        return None, "십의 자리 또는 LCD 잘림"
    return warp(frame, points, digits), ""


def read_frame(frame, points, digits=4):
    crop, error = _crop(frame, points, digits)
    return Observation(None, 0, [], [], warning=error) if error else decode_lcd(crop, digits)


def _record(movie, locator, i, image, led=None):
    points = locator.locate(image)
    crop, error = _crop(image, points, locator.cfg.digits)
    local = i - getattr(movie, "first", 0)
    record = {
        "frame": i,
        "pts": movie.pts[local],
        "seconds": movie.times[local],
        "led": led,
        "lcd": points.tolist() if crop is not None else [],
        "roi_source": locator.cfg.roi_mode,
        "tracking_confidence": locator.confidence if crop is not None else 0.0,
        "warning": error,
    }
    if locator.refined and crop is not None:
        record["grid_refined"] = True
    return crop, record


# Enough surrounding frames to inspect either side of each LED transition.
PADDING = 12


def measurement_window(times, cfg, led_us):
    """Return local indexes of [first lit, first dark) using the original PTS."""
    if not led_us or cfg.t_on is None or cfg.t_off is None:
        return None
    if not 0 <= cfg.t_on < cfg.t_off or cfg.t_on < times[0] - 1e-5 or cfg.t_off > times[-1] + 1e-5:
        raise ValueError("점등·소등 시각이 영상 범위를 벗어났습니다.")
    # A manually typed marker can be rounded to the UI's five decimal places.
    lo = bisect_left(times, cfg.t_on - 0.000005)
    hi = bisect_left(times, cfg.t_off - 0.000005)
    if lo >= hi:
        raise ValueError("점등 구간에 프레임이 없습니다.")
    return lo, hi


def _lamp_level(frame, led):
    x, y, w, h = cv.boundingRect(np.int32(led))
    roi = frame[y : y + h, x : x + w]
    if not roi.size:
        raise ValueError("LED 영역을 영상 안에 지정하세요.")
    return float(roi.mean())


def measure_roi(movie, cfg, led_us, cancelled):
    levels = []
    for _, frame in movie.frames(cfg.rotation):
        if cancelled():
            raise InterruptedError("LED 분석 중단")
        levels.append(_lamp_level(frame, cfg.led))
    _complete_boundaries(cfg, movie.times, levels, led_us)


def analyze(
    movie, sync, progress=lambda *_: None, cancelled=lambda: False, *, led_us=None, retained=None
):
    cfg = replace(sync, video=movie.path, confirmed=False)
    interval = measurement_window(movie.times, cfg, led_us)
    offset = getattr(movie, "first", 0)
    start, stop = 0, len(movie.pts)
    if interval and not getattr(movie, "review", None):
        start = max(0, interval[0] - PADDING)
        stop = min(stop, interval[1] + PADDING)
        # Reuse the same review clip and tracking reference when a corrected
        # boundary still fits within its margins.
        if retained and 0 <= retained[0] <= interval[0] < interval[1] <= retained[1] <= len(
            movie.pts
        ):
            start, stop = retained
    locator = _Locator(movie, cfg, measured=bool(interval))
    levels, features, frames = [], [], []
    source = (
        movie.frames(cfg.rotation, offset + start, offset + stop)
        if interval
        else movie.frames(cfg.rotation)
    )
    for i, frame in source:
        if cancelled():
            raise InterruptedError("영상 분석 중단")
        if cfg.led:
            levels.append(_lamp_level(frame, cfg.led))
        crop, record = _record(movie, locator, i, frame, levels[-1] if levels else None)
        frames.append(record)
        in_light = not interval or interval[0] <= i - offset < interval[1]
        features.append(extract(crop, cfg.digits) if in_light and crop is not None else None)
        if len(frames) % 20 == 0:
            progress(len(frames), stop - start)
    times = movie.times[start:stop]
    if len(frames) != len(times):
        raise ValueError("영상 구간에서 프레임이 누락되었습니다.")
    _complete_boundaries(cfg, times, levels, led_us)
    # The margin is for manual correction only. Its digits cannot affect
    # calibration, neighbouring-frame votes or the peak at either boundary.
    lo, hi = (interval[0] - start, interval[1] - start) if interval else (0, len(times))
    for k in (*range(lo), *range(hi, len(times))):
        frames[k]["margin"] = True
    obs = decode_sequence(
        features[lo:hi], frames[lo:hi], times[lo:hi], cfg.backlight_mode, cancelled
    )
    values, cfg.phase, cfg.period = candidates(
        times[lo:hi], obs, first_frame=offset + start + lo, check_gaps=bool(interval)
    )
    return Analysis(cfg, values, frames=frames)


def thumbnails(movie, sync, frame, records=None):
    result = {}
    locator = None
    for i, image in movie.frames(sync.rotation, max(0, frame - 2), frame + 3):
        if record := record_for(records, i):
            points = record.get("lcd") or None
        else:
            locator = locator or _Locator(movie, sync)
            points = locator.locate(image)
        crop, _ = _crop(image, points, sync.digits)
        result[i - frame] = crop if crop is not None else image
    return result


def review_crops(movie, data, frames, stop):
    """Key chosen photos by the original reading frame for the batch table."""
    selected = {r.frame: data.photo_frames.get(r.reading_id, r.frame) for r in data.readings}
    photos = {frame: selected.get(frame, frame) for frame in frames}
    chosen = {photo for frame, photo in photos.items() if frame != photo}
    wanted = set(photos.values())
    if not wanted:
        return {}
    images = {}
    cfg = data.sync
    for i, image in movie.frames(cfg.rotation, min(wanted), max(wanted) + 1, wanted=wanted):
        if stop():
            raise InterruptedError("LCD 비교 취소")
        if (row := record_for(data.frames, i)) and row.get("lcd"):
            images[i] = warp(image, row["lcd"], cfg.digits)
        elif i in chosen:
            # As in thumbnails(), a manually chosen frame without an LCD ROI
            # shows the full image. Avoid retaining many full-resolution frames.
            scale = min(1.0, 360 / image.shape[1], 160 / image.shape[0])
            images[i] = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    return {frame: images[photo] for frame, photo in photos.items() if photo in images}


def locate_led(movie, led_us):
    """Compatibility helper returning the detected external red LED rectangle."""
    from .red_led import detect_red_led

    result = detect_red_led(movie, led_us)
    return result[0] if result else []


def _preview(movie, sync, index, record):
    frame = movie.at(index, sync.rotation)
    if record is not None:
        crop, _ = _crop(frame, record.get("lcd") or None, sync.digits)
    else:
        locator = _Locator(movie, sync)
        if index and sync.roi_mode == "auto":
            locator.locate(movie.at(getattr(movie, "first", 0), sync.rotation))
        crop, record = _record(movie, locator, index, frame)
        sample = extract(crop, sync.digits) if crop is not None else None
        decode_sequence([sample], [record], [record["seconds"]], sync.backlight_mode)
    return frame, crop, record


def guide(movie, sync, index, record=None, *, include_record=False):
    """Original and rectified LCD with the predicted cell and decimal locations."""
    frame, crop, record = _preview(movie, sync, index, record)
    if crop is not None:
        for k in range(sync.digits):
            cv.rectangle(crop, (90 * k, 0), (90 * k + 89, 159), (28, 103, 186), 2)
        cv.circle(crop, ((sync.digits - 2) * 90 - 5, 153), 6, (215, 72, 30), 2)
    message = (
        "점등 구간 밖 · 시각 보정용"
        if record.get("margin")
        else record.get("text") or record.get("warning") or "LCD 위치를 확인하세요."
    )
    result = frame, crop, record.get("lcd", []), message
    return (*result, record) if include_record else result


def diagnostics(movie, sync, index, record=None):
    frame, crop, record = _preview(movie, sync, index, record)
    original = brightness = color = None
    if crop is not None:
        x, y, w, h = cv.boundingRect(np.float32(record["lcd"]))
        original = frame[y : y + h, x : x + w].copy()
        brightness, color = maps(crop)
    return {
        "original": original,
        "rectified": crop,
        "brightness": brightness,
        "color": color,
        "record": record,
    }


def reanalyze(movie, cfg, previous, emit, stop, *, led_us=None):
    """Keep frame edits, but require fresh approval when the OCR evidence changes."""
    retained = None
    if previous.sync.clip and previous.frames and previous.sync.video == cfg.video:
        retained = (previous.frames[0]["frame"], previous.frames[-1]["frame"] + 1)
    analysis = analyze(movie, cfg, emit, stop, led_us=led_us, retained=retained)
    if cfg.led == previous.sync.led:
        # A purely optical reanalysis may not infer missing or overwrite edited LED times.
        analysis.sync.t_on, analysis.sync.t_off = cfg.t_on, cfg.t_off
    old = {r.reading_id: r for r in previous.readings}
    current = {r.reading_id for r in analysis.readings}
    # Automatically chosen frame IDs can shift as the time grid changes. Only
    # hand-edited records must survive as extra rows in the new revision.
    edited = {
        e.reading_id for e in previous.edits if e.action not in ("auto_approve", "invalidate")
    }
    analysis.edits = [
        e for e in previous.edits if e.reading_id in current or e.reading_id in edited
    ]
    decisions, before_exclusion = edit_decisions(previous.edits)
    for r in previous.readings:
        if r.reading_id in edited and r.reading_id not in current:
            analysis.readings.append(replace(r, warning="이전 판독 · 재검토 필요"))
    for r in analysis.readings:
        key = r.reading_id
        _, approved = before_exclusion.get(key, decisions.get(key, (None, None)))
        if approved and (old.get(key) != r or key not in edited):
            analysis.edits.append(Edit(key, "invalidate"))
    analysis.readings.sort(key=lambda r: r.frame)
    if previous.sync.video == analysis.sync.video:
        # Do not resurrect obsolete readings just to keep a photo. The frame
        # itself must still be present when re-trimming a measurement.
        for reading in analysis.readings:
            key = reading.reading_id
            photo = previous.photo_frames.get(key)
            if photo is None:
                continue
            before = record_for(previous.frames, photo)
            after = record_for(analysis.frames, photo)
            if analysis.frames and after is None:
                continue
            if before and after and before.get("pts") != after.get("pts"):
                continue
            analysis.set_photo(key, photo)
    return analysis
