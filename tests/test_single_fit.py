"""Equation fitting uses the real peak weights, never the ADC interpolation table."""

from math import inf, log1p, nan

import numpy as np
import pytest

from grip_analysis.single_fit import fit_responses
from grip_analysis.single_run import Curve, Point


def observations(x, y):
    used = tuple(Point(str(i), adc, kg) for i, (kg, adc) in enumerate(zip(x, y, strict=True)))
    excluded = Point("rejected", 999, 40, "과변동")
    return Curve((*used, excluded), used, (0, 1), (0, 1), None)


def test_log_fit_and_analytic_inverse_between_and_beyond_observations():
    x = [0.1, 0.28, 1.25, 3.85, 6.52, 7.75]
    curve = observations(x, [95 * log1p(v / 0.04) for v in x])
    fits = fit_responses(curve)
    assert next(iter(fits)) == "log"
    fit = fits["log"]
    assert (fit.a, fit.b, fit.c) == pytest.approx((0, 95, 0.04), rel=1e-5)
    assert fit.rmse < 1e-4 and fit.r2 == pytest.approx(1)
    mae, count = fit.inverse_error(curve)
    assert mae < 1e-5 and count == len(x)
    assert fit.high_kg == 7.75 and fit.high_adc < 999
    for force in (0, 0.05, 2.8, 9, 15):
        adc = fit.continuous_adc(force)
        assert adc == pytest.approx(95 * log1p(force / 0.04), abs=1e-4)
        assert fit.kg(adc) == pytest.approx(force, abs=1e-9)
        expected = "in_range" if force == 2.8 else "extrapolated"
        assert fit.status(force, adc) == expected
    assert fit.status(fit.kg(1023), 1023) == "outside_display"


def test_saturation_inverse_is_guarded_at_both_limits():
    x = [0.1, 0.2, 2.5, 4, 10]
    fit = fit_responses(observations(x, [200 + 500 * v / (v + 2) for v in x]))["saturation"]
    assert (fit.a, fit.b, fit.c) == pytest.approx((200, 500, 2), rel=1e-5)
    assert fit.adc(2) == pytest.approx(450)
    assert fit.kg(450) == pytest.approx(2)
    assert fit.kg(fit.a) == 0 and fit.kg(fit.a - 0.01) is None
    assert fit.kg(fit.a + fit.b) is None and fit.kg(900) is None
    assert fit.status(fit.kg(900), 900) == "undefined"
    assert fit.status(fit.kg(699), 699) == "outside_display"


def test_raw_duplicates_and_residuals_are_in_adc_units():
    x = [0.1, 0.5, 1, 1.2, 2, 3, 4, 6, 8, 9, 10]
    y = [210, 270, 320, 350, 400, 446, 485, 500, 499, 500, 500]
    fits = fit_responses(observations(x, y))
    assert set(fits) == {"log", "linear", "saturation"}
    for fit in fits.values():
        predicted = [fit.continuous_adc(kg) for kg in x]
        residual = np.subtract(y, predicted)
        assert fit.r2 == pytest.approx(1 - (residual @ residual) / np.sum((y - np.mean(y)) ** 2))
        assert fit.rmse == pytest.approx(np.sqrt(np.mean(residual**2)))
        lo, hi = fit.supported_kg()
        assert fit.low_kg <= lo < hi <= fit.high_kg
        assert fit.status(lo - 0.01, fit.adc(lo - 0.01)) == "extrapolated"
        assert fit.status(hi + 0.01, fit.adc(hi + 0.01)) == "extrapolated"
        assert fit.status((lo + hi) / 2, fit.adc((lo + hi) / 2)) == "in_range"


def test_two_points_and_hardware_domain():
    fits = fit_responses(observations([1, 2], [200, 300]))
    assert list(fits) == ["linear"]
    fit = fits["linear"]
    assert (fit.a, fit.b) == (100, 100)
    assert fit.adc(20) is None
    assert fit.kg(50) is None
    for value in (-1, nan, inf):
        assert fit.adc(value) is None and fit.kg(value) is None
    assert fit.kg(1023) == pytest.approx(9.23)
    assert fit.kg(1024) is None
    assert fit.status(1, 200) == fit.status(2, 300) == "in_range"
    assert fit.status(20, fit.adc(20)) == "undefined"


@pytest.mark.parametrize("adcs", [[400, 300, 200], [10, 10, 10], [1, 2, nan]])
def test_no_positive_relationship(adcs):
    with pytest.raises(ValueError, match="측정값"):
        fit_responses(observations([1, 2, 3], adcs))


def test_inverse_error_only_counts_finite_nonnegative_results():
    fit = fit_responses(observations([1, 2], [200, 300]))["linear"]
    curve = observations([0.5, 1.25, 2], [50, 200, 310])
    assert fit.inverse_error(curve) == (pytest.approx(0.175), 2)
    assert fit.inverse_error(observations([1, 2], [50, 90])) == (None, 0)


def test_large_log_inverse_does_not_overflow():
    x = [0.1, 1, 3, 10]
    fit = fit_responses(observations(x, [log1p(v / 0.001) for v in x]))["log"]
    assert fit.kg(1023) is None


def test_board_code_rounds_half_up_only_after_evaluating_the_equation():
    fit = fit_responses(observations([1, 2], [150, 200]))["linear"]
    for kg, expected in [(2.4499, 222), (2.45, 223), (2.4501, 223), (2.75, 238)]:
        assert type(fit.adc(kg)) is int and fit.adc(kg) == expected
    assert fit.kg(fit.adc(2.75)) == pytest.approx(2.76)
    assert fit.continuous_adc(2.75) == 237.5
    assert fit.formula.startswith("ADC = round(") and "kgf" in fit.inverse_formula
    fit = fit_responses(observations([1, 2], [0, 100]))["linear"]
    assert fit.adc(1) == 0 and fit.adc(11.23) == 1023
    assert fit.adc(0.9999) is None and fit.adc(11.2301) is None
