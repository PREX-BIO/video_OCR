"""Seed the LCD from pale yellow-green backlighting and seven-segment landmarks."""

import cv2 as cv
import numpy as np
import pytest

from grip_analysis.demo import display
from grip_analysis.panel_seed import measurement_panel
from grip_analysis.video import read_frame


def _panel(value, angle, *, dot=True):
    image = np.full((500, 760, 3), 60, np.uint8)
    bezel = image[145:355, 110:650]
    # B is almost equal to R in the lit field, but much higher on its strokes.
    bezel[:] = [157, 228, 161]
    digits = display(value, 4)
    if not dot:
        digits[149:159, -190:-181] = [212, 241, 231]
    glyphs = np.where(digits[:, :, :1] > 200, bezel[0, 0], [104, 190, 145]).astype(np.uint8)
    bezel[11:199, 55:483] = cv.resize(glyphs, (428, 188))
    return cv.warpAffine(image, cv.getRotationMatrix2D((380, 250), angle, 1), (760, 500))


@pytest.mark.parametrize("angle", [-25, 0, 15])
@pytest.mark.parametrize("value", [0, 9.95, 10, 17.25])
def test_register_all_cells_from_strokes(value, angle):
    image = _panel(value, angle)
    points = measurement_panel(image)
    assert points is not None
    assert read_frame(image, points).kg == value


def test_cropped_bezel_preserves_tens_after_initial_blank():
    image = _panel(0, -15)[:, 135:]
    points = measurement_panel(image)
    assert points is not None and points[:, 0].min() > 0
    assert read_frame(_panel(10.25, -15)[:, 135:], points).text == "10.25"


def test_colour_or_missing_decimal_alone_cannot_lock_tracker():
    assert measurement_panel(_panel(0, 15, dot=False)) is None
    rectangle = np.zeros((300, 600, 3), np.uint8)
    rectangle[40:250, 30:570] = [157, 228, 161]
    assert measurement_panel(rectangle) is None
