"""Sample a rectified RGB display. Geometry is shared by the two lighting models."""

from dataclasses import dataclass
from functools import lru_cache

import cv2 as cv
import numpy as np

BACKLIGHT_ON = "BACKLIGHT_ON"
BACKLIGHT_OFF = "BACKLIGHT_OFF"
TRANSITION = "TRANSITION"
UNKNOWN = "UNKNOWN"

# Top, upper right, lower right, bottom, lower left, upper left, middle.
CENTERS = (
    (0.55, 0.052),
    (0.795, 0.26),
    (0.745, 0.74),
    (0.46, 0.967),
    (0.235, 0.74),
    (0.285, 0.26),
    (0.51, 0.50),
)


def channels(rgb):
    """Signed luminance and blue excess. Input comes from PyAV in RGB order."""
    r, g, b = np.moveaxis(rgb.astype(np.float32), -1, 0)
    return np.stack(((r + g + b) / 3, 2 * b - g - r), axis=-1)


@lru_cache(maxsize=8)
def _probes(height, width, digits):
    # Each stroke and its flanking background patches have the same sample count.
    # For outer horizontal bars and dots, only use the inward background.
    probes = []
    grid = np.linspace(-1, 1, 7)
    for j, (x, y) in enumerate((*CENTERS, (0.949, 0.958))):
        horizontal = j in (0, 3, 6)
        dx, dy = (0.11, 0.029) if horizontal else (0.05, 0.081)
        if j == 7:
            dx, dy = 0.034, 0.023
        if horizontal or j == 7:
            u, v = [0, 0, 0], [0, 0.14 if j == 0 else -0.14, 0.14 if j in (0, 6) else -0.14]
        else:
            u, v = [0, -0.19, 0.19], [0, 0, 0]
        probes.append(
            [
                np.stack(np.meshgrid(x + a + grid * dx, y + b + grid * dy), axis=-1).reshape(-1, 2)
                for a, b in zip(u, v, strict=True)
            ]
        )
    px, py = np.moveaxis(np.array(probes), -1, 0)
    xs = ((px + np.arange(digits)[:, None, None, None]) * width / digits).round().astype(int)
    ys = (py * height).round().astype(int)
    return ys.clip(0, height - 1), xs.clip(0, width - 1)


@dataclass
class Features:
    contrast: np.ndarray
    background: np.ndarray
    uneven: np.ndarray
    saturation: np.ndarray
    lighting: tuple


def extract(image, digits):
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=2)
    h, w = image.shape[:2]
    patches = channels(image[_probes(h, w, digits)])
    stroke, left, right = np.moveaxis(np.median(patches, axis=-2), 2, 0)
    background = (left + right) / 2
    contrast = (background - stroke) * np.array([1, -1], dtype=np.float32)
    pixels = image[::5, : w - w % digits, :].reshape(-1, digits, w // digits, 3)[:, :, ::5]
    saturation = (pixels.min(axis=-1) >= 248).mean(axis=(0, 2))
    # Background samples avoid the segments. Ignore highlights and the darkest pixels.
    rgb = np.median(pixels, axis=(0, 2))
    r, g, b = np.median(rgb, axis=0)
    green = (g - r) + 0.6 * (g - b)
    brightness = (r + g + b) / 3
    return Features(contrast, background, np.abs(left - right), saturation, (green, brightness))


def states(samples):
    """Use the clip's colour distribution and adjacent frames, retaining sharp switches."""
    metrics = np.array([s.lighting if s else (np.nan, np.nan) for s in samples])
    good = np.isfinite(metrics[:, 0]) & (metrics[:, 1] > 8) & (metrics[:, 1] < 249)
    result = np.full(len(samples), UNKNOWN, dtype=object)
    if not good.any():
        return result
    green, light = metrics.T
    lo, hi = np.percentile(metrics[good], (10, 90), axis=0)
    if lo[0] < 30 and hi[0] > 40 and hi[0] - lo[0] > 30:
        score = (green - lo[0]) / (hi[0] - lo[0])
        if hi[1] - lo[1] > 40:
            score = 0.82 * score + 0.18 * ((light - lo[1]) / (hi[1] - lo[1])).clip(0, 1)
    else:
        # One lighting condition may occupy the entire recording.
        score = (green + 0.05 * (light - 140)) / 52
    result[good] = TRANSITION
    result[good & (score > 0.65)] = BACKLIGHT_ON
    result[good & (score < 0.35)] = BACKLIGHT_OFF
    # Require a confirming neighbour before a reversal. Look ahead so an
    # abrupt, sustained switch is still timestamped on its first frame.
    for i in range(1, len(result) - 1):
        previous = result[i - 1]
        if previous not in (BACKLIGHT_ON, BACKLIGHT_OFF) or not good[i]:
            continue
        if result[i + 1] == previous or (result[i] != TRANSITION and result[i + 1] == TRANSITION):
            result[i] = previous
    return result


def maps(crop):
    """Local contrasts for visual inspection, independently scaled to the display."""
    lum, blue = np.moveaxis(channels(crop), -1, 0)

    def render(plane):
        # Closing fills dark strokes without applying one threshold to the whole LCD.
        background = cv.morphologyEx(plane, cv.MORPH_CLOSE, np.ones((23, 23), np.uint8))
        diff = background - plane
        scaled = np.clip(diff * (235 / max(8, np.percentile(diff, 96))), 0, 255)
        return cv.cvtColor(scaled.astype("uint8"), cv.COLOR_GRAY2RGB)

    return render(lum), render(-blue)
