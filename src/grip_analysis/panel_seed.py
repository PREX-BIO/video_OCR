"""Register an LCD once from its bezel, seven-segment strokes and decimal point."""

import cv2 as cv
import numpy as np

from .lcd import CENTERS, channels
from .ocr import decode_lcd

# Rectify the entire bezel into a common grid before matching individual strokes.
# In these units a digit cell is about 87 × 180, centered vertically.
_BEZEL = (440, 200)
_CELL = np.float32([87, 180])
_ORIGIN = np.float32([46, 10])
_DOT = np.float32([1.949, 0.958])
_GRID = np.float32([(i + x, y) for i in range(1, 4) for x, y in CENTERS])
_BOX = np.float32([[0, 0], [4, 0], [4, 1], [0, 1]])
_HORIZONTAL = np.tile([True, False, False, True, False, False, True], 3)
_SIZE = np.float32([90, 160])
_PAD = np.float32([72, 40])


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
    distance = np.linalg.norm(strokes[:, None] - (_GRID * _CELL + _ORIGIN), axis=2)
    nearby = distance.min(axis=1) < 18
    if nearby.sum() < 8:
        return None
    template = _GRID[distance.argmin(axis=1)[nearby]]
    mat, good = cv.estimateAffine2D(template, strokes[nearby], ransacReprojThreshold=4)
    if mat is None or good.sum() < 8 or np.ptp(template[good.ravel() > 0, 0]) < 1.5:
        return None
    # The decimal is an independent check. It was not used to fit the bars.
    if np.linalg.norm(mat @ [*_DOT, 1] - centers[dot][0]) > 7:
        return None
    return cv.transform(_BOX[None], mat)[0]


def _landmarks(crop):
    """Find candidate bars and isolated decimal points in a padded, roughly aligned LCD."""
    light, blue = np.moveaxis(channels(crop), -1, 0)
    field = light - 0.5 * blue
    # A local background also works on an unlit LCD with a red cast on one side.
    response = cv.morphologyEx(field, cv.MORPH_CLOSE, np.ones((23, 23), np.uint8)) - field
    x, y = _PAD.astype(int)
    level = np.percentile(response[y:-y, x + 90 : -x], 96)
    dots, bars, horizontal = [], [], []
    if level < 10:
        return dots, bars, horizontal
    # Choose thresholds relative to the strongest bars. Light bars split from
    # their neighbours at different levels across a reflective panel.
    for fraction in (0.18, 0.27, 0.36, 0.45, 0.55, 0.65):
        mask = cv.erode(np.uint8(response > fraction * level), np.ones((3, 3), np.uint8))
        _, _, stats, centers = cv.connectedComponentsWithStats(mask)
        _, _, w, h, area = stats.T
        near = np.all(np.abs(centers - (_DOT * _SIZE + _PAD)) < [49, 30], axis=1)
        dot = near & (w >= 6) & (w < 22) & (h >= 6) & (h < 22) & (area > 34)
        across = (w >= 26) & (w < 71) & (h >= 7) & (h < 27) & (area > 180)
        down = (w >= 7) & (w < 32) & (h >= 46) & (h < 89) & (area > 300)
        dots.extend(centers[dot])
        bars.extend(centers[across | down])
        horizontal.extend(across[across | down])
    return dots, np.asarray(bars), np.asarray(horizontal)


def _registered_boxes(dots, bars, horizontal):
    """Match the three occupied cells. Do not assume the tens digit is blank."""
    if not dots or len(bars) < 8:
        return
    # Bound work on cluttered backgrounds. Cluster repeated observations of
    # the same dot before fitting. The dot itself is held out of the fit.
    locations, counts = np.unique(np.round(dots), axis=0, return_counts=True)
    for dot in locations[np.argsort(-counts)[:5]]:
        for pitch in (90, 100, 80):
            predicted = dot + (_GRID - _DOT) * [pitch, 160]
            distances = np.linalg.norm(predicted[:, None] - bars, axis=2)
            distances[_HORIZONTAL[:, None] != horizontal] = np.inf
            near = distances.min(axis=0) < 22
            indices = distances.argmin(axis=0)
            unique = np.unique(indices[near])
            if len(unique) < 8:
                continue
            # Each distinct stroke gets one vote, regardless of threshold count.
            centers = np.float32([np.median(bars[near & (indices == i)], axis=0) for i in unique])
            grid = _GRID[unique]
            mat, good = cv.estimateAffine2D(grid, centers, ransacReprojThreshold=6)
            if mat is None or good.sum() < 8:
                continue
            span = np.ptp(grid[good.ravel() > 0], axis=0)
            if span[0] < 1.5 or span[1] < 0.4:
                continue
            if not (68 < mat[0, 0] < 120 and 128 < mat[1, 1] < 195):
                continue
            if abs(mat[0, 1]) > 36 or abs(mat[1, 0]) > 14:
                continue
            error = np.linalg.norm(mat @ [*_DOT, 1] - dot)
            if error <= 8:
                yield cv.transform(_BOX[None], mat)[0], good.sum() - 0.1 * error


def refine_panel(image, points):
    """Recover a misaligned four-cell seed once, without moving a readable one."""
    rect = _BOX * _SIZE
    source = np.float32(points)
    if not cv.isContourConvex(source) or cv.contourArea(source) < 1:
        return None
    if (source < 0).any() or (source >= image.shape[1::-1]).any():
        return None
    original = cv.warpPerspective(image, cv.getPerspectiveTransform(source, rect), (360, 160))
    if decode_lcd(original).text:
        return None
    transform = cv.getPerspectiveTransform(source, rect + _PAD)
    crop = cv.warpPerspective(image, transform, (504, 240), borderMode=cv.BORDER_REPLICATE)
    inverse = cv.getPerspectiveTransform(rect + _PAD, source)
    best, result = 0.0, None
    for box, support in _registered_boxes(*_landmarks(crop)):
        corners = cv.perspectiveTransform(box[None], inverse)[0]
        if (corners < 0).any() or (corners >= image.shape[1::-1]).any():
            continue
        if not cv.isContourConvex(corners):
            continue
        aligned = cv.warpPerspective(image, cv.getPerspectiveTransform(corners, rect), (360, 160))
        obs = decode_lcd(aligned)
        quality = support + 4 * obs.confidence
        if obs.confidence >= 0.4 and quality > best:
            best, result = quality, corners
    return result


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
