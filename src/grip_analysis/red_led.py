"""Find a red external timing lamp from its edges and sustained emission.

Only two small RGB frames are needed at a time.  The red lens can stay red while
off, and a lit LED can have a white centre, so colour alone cannot time an edge.
"""

from dataclasses import dataclass
from math import hypot

import cv2 as cv
import numpy as np


def _scan_frames(movie, rotation):
    """Downscale in the decoder before RGB conversion. Keep original PTS and geometry."""
    from .video import Movie

    if not isinstance(movie, Movie):
        for i, image in movie.frames(rotation):
            yield i, image, image.shape[:2]
        return

    import av

    with av.open(movie.path) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        for i, frame in enumerate(container.decode(stream)):
            if i >= len(movie.pts) or frame.pts != movie.pts[i]:
                raise ValueError("LED 탐색 중 영상 시각이 달라졌습니다.")
            h, w = frame.height, frame.width
            scale = min(1, 480 / max(h, w))
            image = frame.to_ndarray(
                format="rgb24", width=round(w * scale), height=round(h * scale)
            )
            turns = (int(frame.rotation) - rotation) // 90
            if turns:
                image = np.ascontiguousarray(np.rot90(image, turns))
            yield i, image, (w, h) if turns % 2 else (h, w)


@dataclass(frozen=True)
class _Spot:
    x: int
    y: int
    radius: int
    red: float = 0
    brightness: float = 0

    def bounds(self, shape, *, core=False):
        h, w = shape
        r = self.radius
        # A close-up can show a broad red halo over a lens that is red even
        # when off. Measure the inner emitter for both edges and the full
        # plateau, keeping the wider footprint for tracking and the overlay.
        if core and r >= 4:
            r //= 2
        return (
            max(0, self.x - r),
            max(0, self.y - r),
            min(w, self.x + r + 1),
            min(h, self.y + r + 1),
        )

    def core(self, image):
        x, y, right, bottom = self.bounds(image.shape[:2], core=True)
        r, g, b, _ = cv.mean(image[y:bottom, x:right])
        return r, (r + g + b) / 3


def _spots(image):
    r, g, b = cv.split(image)
    # The red/orange halo surrounds the brightest part of the emitter.
    mask = np.uint8((r >= 185) & (cv.subtract(r, cv.max(g, b)) >= 42))
    _, _, stats, centers = cv.connectedComponentsWithStats(mask)
    spots = []
    for j in 1 + np.argsort(stats[1:, -1])[::-1]:
        _, _, w, h, area = map(int, stats[j])
        if area < 4:
            break
        if area > mask.size * 0.05 or not 0.4 <= w / h <= 2.5 or area < 0.14 * w * h:
            continue
        x, y = map(round, centers[j])
        if any(hypot(s.x - x, s.y - y) <= 2.5 * s.radius for s in spots):
            continue
        radius = max(1, min(w, h) // 5)
        red, brightness = _Spot(x, y, radius).core(image)
        spots.append(_Spot(x, y, radius, red, brightness))
        if len(spots) >= 16:
            break
    return spots


def _rise(on, off, spot):
    """Require an abrupt local increase in red intensity or core luminance."""
    red, brightness = spot.core(off)
    strength = max(spot.red - red, spot.brightness - brightness)
    if strength < 30:
        return 0
    # A whole-scene exposure jump should not switch a static red button on.
    scene = cv.mean(on)[0] - cv.mean(off)[0]
    return strength - max(0, scene)


def _position(image, spot):
    """Prefer an emitter above or left of the LCD. Never time the LCD itself."""
    r, g, b = cv.split(image)
    green = np.uint8((g > 100) & (cv.subtract(g, r) > 32) & (g >= b))
    contours, _ = cv.findContours(green, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv.contourArea, reverse=True):
        area = cv.contourArea(contour)
        if area < 0.005 * green.size:
            break
        box = cv.minAreaRect(contour)
        w, h = sorted(box[1], reverse=True)
        if h < 1 or not 1.4 <= w / h <= 4 or area < 0.45 * w * h:
            continue
        if cv.pointPolygonTest(cv.boxPoints(box), (spot.x, spot.y), False) >= 0:
            return 0
        x, y, width, height = cv.boundingRect(contour)
        return 2 if abs(spot.x - x) <= width * 0.55 and abs(spot.y - y) <= height else 1
    # Without a clear backlit panel, rely on the red pulse itself.
    return 1


def _sustained(history, first, last, start, end, side):
    """Allow small movements and occasional missed frames during exposure changes."""
    if max(start.radius, end.radius) > 3 * min(start.radius, end.radius):
        return False
    if hypot(start.x - end.x, start.y - end.y) > 0.18 * side:
        return False
    radius = max(4, 0.04 * side, 2 * max(start.radius, end.radius))
    # A red lens can remain visible between two short flashes. Require a bright
    # emitter throughout, not just a red object at the same position.
    min_red = min(start.red, end.red) - 25
    min_brightness = min(start.brightness, end.brightness) - 25
    missed = consecutive = 0
    for i in range(first, last):
        t = (i - first) / (last - first - 1)
        x, y = start.x + t * (end.x - start.x), start.y + t * (end.y - start.y)
        if not any(
            min(start.radius, end.radius) / 3 <= s.radius <= 3 * max(start.radius, end.radius)
            and hypot(s.x - x, s.y - y) <= radius
            and s.red >= min_red
            and s.brightness >= min_brightness
            for s in history[i]
        ):
            missed += 1
            consecutive += 1
            if consecutive > 3:
                return False
        else:
            consecutive = 0
    return missed <= 0.08 * (last - first)


def detect_red_led(movie, led_us, rotation=0, progress=lambda *_: None, cancelled=lambda: False):
    """Return (lamp ROI, switch-on PTS, switch-off PTS) for one unambiguous pulse."""
    times = movie.times
    if not led_us or led_us <= 0 or len(times) < 5 or times[-1] - times[0] < led_us / 1e6:
        return None
    duration = led_us / 1e6
    history, starts, matches = {}, [], []
    oldest = 0
    previous = None
    for i, image, full_shape in _scan_frames(movie, rotation):
        if cancelled():
            raise InterruptedError("빨간 LED 탐색 중단")
        if i % 30 == 0:
            progress(i, len(times))
        spots = _spots(image)
        history[i] = spots
        if previous is not None:
            edge = (times[i - 1] + times[i]) / 2
            # Bound memory even if the phone continued filming long after the trial.
            while oldest < i - 1 and edge - times[oldest] > duration + 0.25:
                del history[oldest]
                oldest += 1
            starts = [p for p in starts if edge - p[0] <= duration + 0.25]
            for spot in spots:
                strength = _rise(image, previous, spot)
                if strength >= 30 and (priority := _position(image, spot)):
                    starts.append((edge, i, spot, priority, strength))
            for end in history[i - 1]:
                fall = _rise(previous, image, end)
                if fall < 30:
                    continue
                for t_on, first, start, priority, rise in starts:
                    tolerance = min(
                        0.25,
                        max(0.04, times[first] - times[first - 1], times[i] - times[i - 1]) * 1.5,
                    )
                    if i - first < 3 or abs(edge - t_on - duration) > tolerance:
                        continue
                    if _sustained(history, first, i, start, end, min(image.shape[:2])):
                        matches.append((priority, rise + fall, t_on, edge, start, end))
        previous = image
    if not matches or i + 1 != len(times):
        return None
    priority, _, on, off, start, end = max(matches, key=lambda m: m[:2])
    # A second pulse remains ambiguous even if the LCD backlight changed between pulses.
    for p, _, t_on, t_off, other, _ in matches:
        if abs(t_on - on) > 0.08 or abs(t_off - off) > 0.08:
            return None
        if p == priority and (
            hypot(other.x - start.x, other.y - start.y) > 2 * max(start.radius, other.radius)
        ):
            return None
    # Show both core positions in the alignment overlay when the phone moved.
    a, b = start.bounds(image.shape[:2]), end.bounds(image.shape[:2])
    x, y = min(a[0], b[0]), min(a[1], b[1])
    right, bottom = max(a[2], b[2]), max(a[3], b[3])
    sy, sx = np.array(full_shape) / image.shape[:2]
    roi = [[round(x * sx), round(y * sy)], [round(right * sx) - 1, round(bottom * sy) - 1]]
    return roi, float(on), float(off)
