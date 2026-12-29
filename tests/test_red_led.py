"""The external LED must have a complete red pulse, independent of the LCD."""

import cv2 as cv
import numpy as np
import pytest

from grip_analysis.red_led import detect_red_led


class FixtureMovie:
    """Variable-rate synthetic footage with the measurement well before the midpoint."""

    pts = tuple(900 + i * 20 + i % 3 for i in range(175))
    times = tuple((p - 900) / 1000 for p in pts)

    def __init__(self, *lamps, pulses=((8, 58),), color=(255, 40, 10), off=False, jitter=False):
        self.lamps = lamps
        self.pulses = pulses
        self.color = color
        self.off = off
        self.jitter = jitter

    def frames(self, rotation=0):
        for i in range(len(self.pts)):
            image = np.full((140, 240, 3), 74, np.uint8)
            image[55:120, 42:215] = (35, 205, 100) if i < 34 and not self.off else 85
            # A red button and a white reflection are not timing lamps.
            image[120:129, 110:121] = (235, 50, 25)
            image[3:10, 140:148] = 250 if 9 <= i < 60 else 30
            for x, y in self.lamps:
                if self.jitter:
                    x += i % 3 - 1
                    y += i // 18
                cv.circle(image, (x, y), 7, (150, 40, 18), -1)
                if any(a <= i < b for a, b in self.pulses):
                    cv.circle(image, (x, y), 7, self.color, -1)
                    cv.circle(image, (x, y), 4, (255, 255, 245), -1)
            yield i, np.rot90(image, -rotation // 90)


@pytest.mark.parametrize("off", [True, False])
def test_led_pts_shake_white_core_and_backlight_switch(off):
    movie = FixtureMovie((45, 26), jitter=True, off=off)
    roi, start, end = detect_red_led(movie, 1_000_004)
    assert roi[0][0] <= 45 <= roi[1][0] and roi[0][1] <= 27 <= roi[1][1]
    assert start == pytest.approx((movie.times[7] + movie.times[8]) / 2)
    assert end == pytest.approx((movie.times[57] + movie.times[58]) / 2)


def test_prefers_display_upper_left_over_other_lamp():
    movie = FixtureMovie((45, 26), (210, 30))
    roi, *_ = detect_red_led(movie, 1_000_000)
    assert roi[0][0] <= 45 <= roi[1][0]


def test_rect_rotates_with_video():
    roi, *_ = detect_red_led(FixtureMovie((45, 26)), 1_000_000, rotation=90)
    assert roi[0][0] <= 113 <= roi[1][0] and roi[0][1] <= 45 <= roi[1][1]


@pytest.mark.parametrize(
    "movie",
    [
        FixtureMovie(),
        FixtureMovie((45, 26), color=(15, 35, 255)),  # BGR confusion
        FixtureMovie((45, 26), color=(240, 240, 240)),
        FixtureMovie((45, 26), (78, 22)),  # equal placement and duration
        FixtureMovie((45, 26), pulses=((6, 56), (80, 130))),
        FixtureMovie((45, 26), pulses=((8, 18), (45, 58))),  # two short reflections
        FixtureMovie((45, 26), pulses=((8, 49),)),
        FixtureMovie((45, 26), pulses=((0, 50),)),
        FixtureMovie((45, 26), pulses=((125, 175),)),
        FixtureMovie((95, 80)),  # inside the LCD
    ],
)
def test_no_guess_from_invalid_or_ambiguous_signals(movie):
    assert detect_red_led(movie, 1_000_000) is None


def test_two_flashes_on_a_permanently_red_lens_do_not_form_one_pulse():
    class Glints(FixtureMovie):
        def frames(self, rotation=0):
            for i, image in super().frames(rotation):
                cv.circle(image, (44, 25), 8, (213, 34, 5), -1)
                if 8 <= i < 20 or 40 <= i < 58:
                    cv.circle(image, (44, 25), 5, (255, 250, 250), -1)
                yield i, image

    assert detect_red_led(Glints(), 1_000_000) is None


def test_small_bright_emitter_inside_a_large_red_lens():
    class CloseUp(FixtureMovie):
        def frames(self, rotation=0):
            for i, image in super().frames(rotation):
                # Only the yellow emitter changes. The surrounding red lens
                # makes the mean change across an 11x11 patch less than 30.
                image[14:39, 24:67] = (224, 72, 30)
                if any(a <= i < b for a, b in self.pulses):
                    image[24:29, 43:48] = (255, 246, 135)
                yield i, image

    movie = CloseUp()
    roi, on, off = detect_red_led(movie, 1_000_000)
    assert roi[0][0] <= 45 <= roi[1][0] and roi[0][1] <= 26 <= roi[1][1]
    assert on == pytest.approx((movie.times[7] + movie.times[8]) / 2)
    assert off == pytest.approx((movie.times[57] + movie.times[58]) / 2)
    # Only the halo persists between flashes. The emitter must stay on too.
    assert detect_red_led(CloseUp(pulses=((8, 20), (40, 58))), 1_000_000) is None


def test_exposure_change_on_static_red_button_is_not_a_pulse():
    class ExposureChange(FixtureMovie):
        def frames(self, rotation=0):
            for i, image in super().frames(rotation):
                cv.circle(image, (44, 25), 8, (170, 34, 5), -1)
                if 8 <= i < 58:
                    image = cv.add(image, (75, 75, 75))
                yield i, image

    assert detect_red_led(ExposureChange(), 1_000_000) is None


def test_requires_board_duration_and_supports_cancellation():
    movie = FixtureMovie((45, 26))
    assert detect_red_led(movie, None) is None
    assert detect_red_led(movie, 10_000_000) is None
    with pytest.raises(InterruptedError):
        detect_red_led(movie, 1_000_000, cancelled=lambda: True)
