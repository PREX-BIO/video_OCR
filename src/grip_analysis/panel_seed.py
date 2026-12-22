"""Register the initial green LCD from the positions of its printed strokes."""

import cv2 as cv
import numpy as np

from .lcd import CENTERS
from .ocr import decode_lcd

# Rectify the entire bezel into a common grid before matching individual strokes.
# In these units a digit cell is about 87 × 180, centered vertically.
_BEZEL = (440, 200)
_CELL = np.float32([87, 180])
_ORIGIN = np.float32([46, 10])
_DOT = np.float32([1.949, 0.958])


def _fit(field):
    # Work in bezel units. Right-aligned cells span about 20% of the bezel width.
    # Use only the three occupied cells. The leading tens cell may be blank.
    low, high = np.percentile(field[12:-12, 100:390], (20, 75))
    mask = np.uint8(field < high - max(10, (high - low) * 0.45))
    # Separate adjacent bars that touch only at antialiased corners.
    _, _, stats, centers = cv.connectedComponentsWithStats(
        cv.erode(mask, np.ones((3, 3), np.uint8))
    )
    _, _, w, h, area = stats.T
    horizontal = (w > 27) & (w < 60) & (h > 6) & (h < 26)
    vertical = (w > 6) & (w < 28) & (h > 55) & (h < 90)
    dot = (
        (w > 5)
        & (w < 24)
        & (h > 5)
        & (h < 24)
        & (area > 36)
        & (np.linalg.norm(centers - (_DOT * _CELL + _ORIGIN), axis=1) < 18)
    )
    if dot.sum() != 1:
        return None
    strokes = centers[horizontal | vertical]
    grid = np.array([[i + x, y] for i in range(1, 4) for x, y in CENTERS])
    distance = np.linalg.norm(strokes[:, None] - (grid * _CELL + _ORIGIN), axis=2)
    nearby = distance.min(axis=1) < 18
    if nearby.sum() < 8:
        return None
    template = grid[distance.argmin(axis=1)[nearby]]
    mat, good = cv.estimateAffine2D(template, strokes[nearby], ransacReprojThreshold=4)
    if mat is None or good.sum() < 8 or np.ptp(template[good.ravel() > 0, 0]) < 1.5:
        return None
    # The decimal is an independent check. It was not used to fit the bars.
    if np.linalg.norm(mat @ [*_DOT, 1] - centers[dot][0]) > 7:
        return None
    return cv.transform(np.float32([[[0, 0], [4, 0], [4, 1], [0, 1]]]), mat)[0]


def measurement_panel(image, digits=4):
    """Return a verified seed, or defer to the regular detector when uncertain."""
    if digits != 4:
        return None
    r, g, b = cv.split(image)
    # A yellow-green backlight can have B very close to R.
    mask = np.uint8((cv.subtract(g, r) > 35) & (cv.subtract(g, b) > 10) & (g > 100))
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    plane = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]) * np.float32(_BEZEL)
    target = np.float32([[0, 0], [360, 0], [360, 160], [0, 160]])
    for contour in sorted(contours, key=cv.contourArea, reverse=True):
        if cv.contourArea(contour) < mask.size * 0.002:
            break
        pts = cv.boxPoints(cv.minAreaRect(contour))
        left, right = np.split(pts[np.argsort(pts[:, 0])], 2)
        tl, bl = left[np.argsort(left[:, 1])]
        tr, br = right[np.argsort(right[:, 1])]
        width, height = np.linalg.norm(tr - tl), np.linalg.norm(bl - tl)
        if not 2 * height < width < 3 * height:
            continue
        mat = cv.getPerspectiveTransform(np.float32([tl, tr, br, bl]), plane)
        grid = _fit(cv.warpPerspective(g, mat, _BEZEL))
        if grid is None:
            continue
        points = cv.perspectiveTransform(grid[None], np.linalg.inv(mat))[0]
        # If the lower-left bezel runs out of frame, reserve a small margin
        # within the leading cell for motion. Keep the decimal in its probe.
        pitch = (points[1] - points[0]) / digits
        down = points[3] - points[0]
        if pitch[0] <= 0 or points[3, 0] < -0.1 * pitch[0]:
            continue
        margin = np.clip(0.22 - points[3, 0] / pitch[0], 0, 0.22)
        if margin:
            points[0] += margin * down / digits
            points[1] -= margin * down / digits
            points[2] += margin * (pitch * 0.65 - down * 0.05)
            points[3] += margin * (pitch - down * 0.05)
        if (points < 0).any() or (points >= image.shape[1::-1]).any():
            continue
        rectified = cv.warpPerspective(
            image, cv.getPerspectiveTransform(points, target), (360, 160)
        )
        if decode_lcd(rectified).confidence >= 0.4:
            return points
    return None
