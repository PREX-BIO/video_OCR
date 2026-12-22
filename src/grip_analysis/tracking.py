"""LCD localization from the bezel and motion of the surrounding instrument."""

import cv2 as cv
import numpy as np


def _join_edges(lines):
    """Bridge small gaps in otherwise collinear bezel edges split by reflections."""
    merged = []
    for line in lines:
        d = line[1] - line[0]
        length = np.linalg.norm(d)
        if length < 1 or abs(d[0]) < abs(d[1]):
            continue
        u = d / length
        delta = lines - line[0]
        x = delta @ u
        y = delta @ np.array([-u[1], u[0]])
        same = (
            (np.abs(y).max(axis=1) < max(2, 0.02 * length))
            & (x.min(axis=1) < 1.75 * length)
            & (x.max(axis=1) > -0.75 * length)
        )
        if same.sum() > 1:
            lo, hi = x[same].min(), x[same].max()
            merged.append([line[0] + lo * u, line[0] + hi * u])
    return np.concatenate((lines, merged)) if merged else lines


def _digit_area(gray, u, v, left, top, height, digits):
    """Express the display margins and cell pitch in units of the bezel height."""
    x1 = left + 2.35 * height  # Excludes the kg legend on the right.
    x0 = x1 - digits * 0.524 * height
    y0, y1 = top + height * 0.038, top + height * 1.014
    corners = np.array([u * x0 + v * y0, u * x1 + v * y0, u * x1 + v * y1, u * x0 + v * y1])
    if (corners < 0).any() or (corners >= gray.shape[::-1]).any():
        return None
    # Reject plain rectangles by testing texture inside the bezel.
    x, y = np.mgrid[0.04:0.97:48j, 0.09:0.9:20j]
    samples = (x0 + x[..., None] * (x1 - x0)) * u + (y0 + y[..., None] * (y1 - y0)) * v
    sx, sy = np.int32(samples).transpose(2, 0, 1)
    return corners if gray[sy, sx].std() >= 4 else None


def unlit_panel(image, digits=4):
    """Find opposing LCD edges even when glare breaks the outer contour."""
    gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
    scale = min(1.0, 960 / max(gray.shape))
    gray = cv.resize(gray, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    detected = cv.createLineSegmentDetector().detect(gray)[0]
    if detected is None:
        return None
    lines = detected.reshape(-1, 2, 2)
    lengths = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1)
    lines = _join_edges(lines[np.argsort(-lengths)[:60]])
    best, corners = 0, None
    for line in lines:
        dx = line[1] - line[0]
        length = np.linalg.norm(dx)
        if length < 0.09 * min(gray.shape):
            continue
        if abs(dx[0]) <= abs(dx[1]):
            continue
        u = np.sign(dx[0]) * dx / length
        v = np.array([-u[1], u[0]])
        x, y = lines @ u, lines @ v
        lo, hi = min(line @ u), max(line @ u)
        top = np.mean(line @ v)
        heights = y.mean(axis=1) - top
        span = np.abs(x[:, 0] - x[:, 1])
        overlap = np.minimum(hi, x.max(axis=1)) - np.maximum(lo, x.min(axis=1))
        candidates = (
            (heights > length / 3.1)
            & (heights < length / 1.35)
            & (span > 1.35 * heights)
            & (span < 3.1 * heights)
            & (overlap > heights)
            & (np.abs(y[:, 1] - y[:, 0]) < 0.09 * heights)
        )
        for i in np.flatnonzero(candidates):
            height = heights[i]
            left_edge = min(lo, x[i].min())
            right_edge = max(hi, x[i].max())
            sides = (
                (span < height * 0.12)
                & (np.abs(y.mean(axis=1) - top - 0.5 * height) < 0.2 * height)
                & (np.abs(y[:, 1] - y[:, 0]) > 0.6 * height)
                & (np.abs(y[:, 1] - y[:, 0]) < 1.2 * height)
            )
            for j in np.flatnonzero(sides):
                left = x[j].mean()
                if abs(left - left_edge) > height * 0.23:
                    continue
                if not 1.9 < (right_edge - left) / height < 2.95:
                    continue
                score = min(span[i], length) * abs(y[j, 1] - y[j, 0])
                if score > best:
                    area = _digit_area(gray, u, v, left, top, height, digits)
                    if area is not None:
                        best, corners = score, area
    return None if corners is None else np.float32(corners / scale)


class Tracker:
    """Track bezel landmarks against a fixed reference to avoid cumulative drift."""

    def __init__(self, reference, lcd):
        self.points = np.float32(lcd)
        size = np.linalg.norm(self.points[1] - self.points[0])
        self.scale = 0.5 if size > 300 else 1.0
        gray = self._gray(reference)
        self.ref = self._normalize(gray)
        points = self.points * self.scale
        mask = np.zeros_like(self.ref)
        center = points.mean(axis=0)
        x, y, w, h = cv.boundingRect(points)
        cv.rectangle(mask, (x - w // 3, y - h), (x + w + w // 3, y + 2 * h), 255, -1)
        cv.fillConvexPoly(mask, np.int32(center + 1.1 * (points - center)), 0)
        self.keys = cv.goodFeaturesToTrack(self.ref, 200, 0.02, 6, mask=mask)
        if self.keys is not None:
            # Use wider context to reacquire after a seek, but prioritize the instrument
            # itself for fine alignment. The table behind it may move independently.
            delta = np.abs(self.keys[:, 0] - center)
            near = (delta[:, 0] < w * 0.72) & (delta[:, 1] < h * 1.1)
            self.near = self.keys[near] if near.sum() >= 15 else self.keys
        self.confidence = 1.0
        self.guess = None
        # A plain surround may offer no corner landmarks, but a fixed border is testable.
        mask.fill(0)
        cv.polylines(mask, [np.int32(points)], True, 255, max(5, int(h * 0.24)))
        self.ring = np.where(mask)
        self.border = gray[self.ring].astype(np.float32)

    def _gray(self, image):
        gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
        if self.scale != 1.0:
            gray = cv.resize(gray, None, fx=self.scale, fy=self.scale, interpolation=cv.INTER_AREA)
        return gray

    @staticmethod
    def _normalize(gray):
        # Exposure changes at lamp switch-off can exceed the actual feature contrast.
        gray = gray.astype(np.float32)
        high = gray - cv.blur(gray, (13, 13))
        rms = cv.sqrt(np.maximum(cv.blur(high * high, (13, 13)), 0))
        return np.clip(127 + high * 30 / (5 + rms), 0, 255).astype(np.uint8)

    def _flow(self, image, guess):
        coarse = guess is None
        keys = self.keys if coarse else self.near
        if not coarse:
            image = cv.warpAffine(
                image, guess, self.ref.shape[::-1], flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
            )
        dest, ok, err = cv.calcOpticalFlowPyrLK(
            self.ref, image, keys, None, winSize=(21, 21), maxLevel=4 if coarse else 2
        )
        valid = (ok.ravel() != 0) & (err.ravel() < 18)
        if valid.sum() < 6:
            return None
        mat, inliers = cv.estimateAffine2D(
            keys[valid], dest[valid], ransacReprojThreshold=4 if coarse else 2.5
        )
        if mat is None or inliers.sum() < 6 or inliers.mean() < (0.16 if coarse else 0.4):
            return None
        if not coarse:
            mat = guess @ np.vstack((mat, [0, 0, 1]))
        if not 0.36 < np.linalg.det(mat[:, :2]) < 2.56 or np.linalg.cond(mat[:, :2]) > 1.4:
            return None
        self.confidence = float(inliers.mean() * min(1, inliers.sum() / 16))
        return mat

    def locate(self, image):
        gray = self._gray(image)
        self.confidence = 0.0
        if gray.shape != self.ref.shape:
            return None
        if self.keys is not None and len(self.keys) >= 6:
            normalized = self._normalize(gray)
            mat = self._flow(normalized, self.guess) if self.guess is not None else None
            if mat is None:
                coarse = self._flow(normalized, None)
                if coarse is not None:
                    mat = self._flow(normalized, coarse)
                    if mat is not None:
                        mat = self._flow(normalized, mat)
            self.guess = mat
            if mat is not None:
                return cv.transform(self.points[None] * self.scale, mat)[0] / self.scale
        self.confidence = 0.0
        if self.border.size and self.border.std() > 5:
            current = gray[self.ring].astype(np.float32)
            if current.std() > 5 and np.corrcoef(self.border, current)[0, 1] > 0.82:
                self.confidence = 0.58
                return self.points.copy()
        return None
