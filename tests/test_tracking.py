import cv2 as cv
import numpy as np
import pytest

from grip_analysis.demo import display
from grip_analysis.tracking import Tracker, unlit_panel


def _unlit(kg):
    canvas = np.full((576, 720, 3), 202, np.uint8)
    canvas[180:390, 90:630] = 96
    digits = display(kg, 4)
    digits[digits[:, :, 0] > 200] = 96
    digits[digits[:, :, 0] < 50] = [42, 49, 58]
    canvas[188:388, 145:582] = cv.resize(digits, (437, 200))
    return canvas, np.float32([[145, 188], [582, 188], [582, 388], [145, 388]])


@pytest.mark.parametrize("angle", [-30, 0, 15])
def test_unlit_bezel_includes_blank_tens(angle):
    image, corners = _unlit(3.15)
    matrix = cv.getRotationMatrix2D((360, 285), angle, 1)
    tilted = cv.warpAffine(image, matrix, (720, 576))
    expected = cv.transform(corners[None], matrix)[0]
    detected = unlit_panel(tilted)
    assert detected is not None
    np.testing.assert_allclose(detected, expected, atol=5)


def test_blank_rectangle_is_not_a_display():
    canvas = np.full((576, 720, 3), 202, np.uint8)
    canvas[180:390, 90:630] = 96
    assert unlit_panel(canvas) is None
    assert unlit_panel(np.zeros_like(canvas)) is None


def test_untextured_static_surround_and_occlusion():
    reference = np.full((240, 440, 3), 100, np.uint8)
    corners = np.float32([[40, 40], [400, 40], [400, 200], [40, 200]])
    reference[40:200, 40:400] = display(0, 4)
    tracker = Tracker(reference, corners)
    reference[40:200, 40:400] = display(12.05, 4)
    np.testing.assert_allclose(tracker.locate(reference), corners, atol=1)
    assert 0 < tracker.confidence < 1
    assert tracker.locate(np.zeros_like(reference)) is None
    assert tracker.confidence == 0


def test_track_bezel_despite_digit_changes_and_reverse_seek():
    reference, corners = _unlit(9.95)
    rng = np.random.default_rng(15)
    for x, y in rng.integers((75, 85), (645, 170), (75, 2)):
        cv.circle(reference, (x, y), 4, (32, 32, 32), -1)
        cv.circle(reference, (x, 575 - y), 3, (32, 32, 32), -1)
    current = reference.copy()
    reference[180:390, 90:630] = [139, 220, 189]
    reference[188:388, 145:582] = cv.resize(display(0, 4), (437, 200))
    tracker = Tracker(reference, corners)
    for angle in (2, 4, -1, 3, 0):
        matrix = cv.getRotationMatrix2D((360, 285), angle, 1 + angle / 100)
        matrix[:, 2] += (8, -3)
        transformed = cv.warpAffine(current, matrix, (720, 576))
        expected = cv.transform(corners[None], matrix)[0]
        np.testing.assert_allclose(tracker.locate(transformed), expected, atol=2)
        assert 0.5 <= tracker.confidence <= 1
    np.testing.assert_allclose(tracker.locate(reference), corners, atol=1)
