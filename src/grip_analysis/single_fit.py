"""Invertible response equations fitted to a single run's unpooled observations."""

from dataclasses import dataclass
from math import ceil, expm1, floor, isfinite, log1p
from statistics import fmean

import numpy as np

from .protocol import ADC_MAX
from .single_run import Curve

MAX_KG = 15.0  # Single-run lookup limit, independent of the original LCD readings.
NAMES = {"log": "로그식", "saturation": "포화식", "linear": "직선식"}
_EPS = 1e-12  # Floating-point noise at the endpoints of a fitted equation.


def round_adc(value: float) -> int:
    """Nearest nonnegative board code, with half codes rounded upward."""
    return floor(value + 0.5)


def bounded_kg(value: float | None) -> float | None:
    """Hide out-of-range estimates, allowing numerical fit noise at the endpoint."""
    if value is None or not 0 <= value <= MAX_KG + 1e-6:
        return None
    return min(value, MAX_KG)


def log_force(adc: float, b: float, c: float) -> float | None:
    """Invert the through-origin log equation used by both calibration paths."""
    if not (0 <= adc <= ADC_MAX and 0 < b and 0 < c and isfinite(b) and isfinite(c)):
        return None
    try:
        value = c * expm1(float(adc) / b)
    except OverflowError:
        return None
    return value if isfinite(value) else None


@dataclass(frozen=True)
class Response:
    kind: str
    a: float
    b: float
    c: float | None
    low_kg: float
    high_kg: float
    low_adc: float
    high_adc: float
    r2: float
    rmse: float

    @property
    def formula(self):
        if self.kind == "log":
            expr = f"{self.b:.7g} × ln(1 + kgf / {self.c:.7g})"
        elif self.kind == "saturation":
            expr = f"{self.a:.7g} + {self.b:.7g} × kgf / (kgf + {self.c:.7g})"
        else:
            expr = f"{self.a:.7g} + {self.b:.7g} × kgf"
        return f"ADC = round({expr})"

    @property
    def inverse_formula(self):
        if self.kind == "log":
            return f"kgf = {self.c:.7g} × (exp(ADC / {self.b:.7g}) − 1)"
        offset = f"(ADC − {self.a:.7g})" if self.a >= 0 else f"(ADC + {-self.a:.7g})"
        if self.kind == "saturation":
            return f"kgf = {self.c:.7g} × {offset} / ({self.a + self.b:.7g} − ADC)"
        return f"kgf = {offset} / {self.b:.7g}"

    def adc(self, kg: float) -> int | None:
        value = self.continuous_adc(kg)
        return round_adc(value) if value is not None else None

    def continuous_adc(self, kg: float) -> float | None:
        """Unquantized model for fitting and its analytical inverse."""
        if not isfinite(kg) or kg < 0:
            return None
        if self.kind == "log":
            value = self.b * log1p(kg / self.c)
        elif self.kind == "saturation":
            value = self.a + self.b * (kg / (kg + self.c))
        else:
            value = self.a + self.b * kg
        if not -_EPS <= value <= ADC_MAX + _EPS:
            return None
        return min(ADC_MAX, max(0.0, value))

    def kg(self, adc: float) -> float | None:
        if not 0 <= adc <= ADC_MAX:
            return None
        if self.kind == "log":
            return log_force(adc, self.b, self.c)
        elif self.kind == "saturation":
            if adc >= self.a + self.b:
                return None
            value = self.c * (adc - self.a) / (self.a + self.b - adc)
        else:
            value = (adc - self.a) / self.b
        return max(0.0, value) if isfinite(value) and value >= -_EPS else None

    def status(self, kg: float | None, adc: float | None) -> str:
        if kg is None or adc is None or not (isfinite(kg) and kg >= 0 and 0 <= adc <= ADC_MAX):
            return "undefined"
        if bounded_kg(kg) is None:
            return "outside_display"
        if not (
            self.low_kg - _EPS <= kg <= self.high_kg + _EPS and self.low_adc <= adc <= self.high_adc
        ):
            return "extrapolated"
        return "in_range"

    def supported_kg(self) -> tuple[float, float]:
        """Intersection of the observed force interval and the observed ADC codes."""
        lo, hi = self.low_kg, self.high_kg
        left = self.kg(ceil(self.low_adc) - 0.5)
        right = self.kg(floor(self.high_adc) + 0.5)
        if left is not None:
            lo = max(lo, left)
        if right is not None:
            hi = min(hi, right)
        return lo, hi

    def inverse_error(self, curve: Curve) -> tuple[float | None, int]:
        """In-sample MAE of the same equation inverted, with explicit coverage."""
        errors = [
            abs(value - point.kg)
            for point in curve.used
            if (value := self.kg(point.adc)) is not None
        ]
        return (fmean(errors) if errors else None, len(errors))


def curved_parameters(x, y, kind, weights=None):
    """Profile the single positive scale c; solve the other coefficients by least squares."""
    # Cover scales well below/above the inputs. A boundary optimum indicates
    # an unidentifiable scale (e.g. a straight line), so omit that candidate.
    left, right = np.log([x.min() * 1e-8, x.max() * 1e5])
    w = 1.0 if weights is None else weights
    for _ in range(5):
        grid = np.linspace(left, right, 81)
        c = np.exp(grid[:, None])
        if kind == "log":
            z = np.log1p(x / c)
            b = np.sum(w * z * y, axis=1) / np.sum(w * z * z, axis=1)
            a = np.zeros_like(b)
        else:
            z = x / (x + c)
            mean_z = np.average(z, axis=1, weights=weights)
            mean_y = np.average(y, weights=weights)
            centered = z - mean_z[:, None]
            b = np.sum(w * centered * (y - mean_y), axis=1) / np.sum(w * centered**2, axis=1)
            a = mean_y - b * mean_z
        errors = np.sum(w * (y - (a[:, None] + b[:, None] * z)) ** 2, axis=1)
        errors[b <= 0] = np.inf
        i = int(np.argmin(errors))
        if i == 0 or i == len(grid) - 1:
            return None
        left, right = grid[i - 1], grid[i + 1]
    return float(a[i]), float(b[i]), float(c[i, 0]), float(errors[i])


def fit_responses(curve: Curve) -> dict[str, Response]:
    """Fit ADC as a function of kg, retaining each accepted observation's weight."""
    x, y = np.asarray([(p.kg, p.adc) for p in curve.used], dtype=float).T
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("승인점에 유효하지 않은 값이 있습니다. 측정값을 확인하세요.")
    dx, dy = x - x.mean(), y - y.mean()
    if dx @ dy <= 0:
        raise ValueError(
            "악력이 증가할 때 ADC도 증가하는 승인점이 필요합니다. 정렬과 측정값을 확인하세요."
        )
    slope = float((dx @ dy) / (dx @ dx))
    intercept = float(y.mean() - slope * x.mean())
    sse = float(np.sum((y - (intercept + slope * x)) ** 2))
    total = float(dy @ dy)
    bounds = (float(x.min()), float(x.max()), float(y.min()), float(y.max()))
    fits = {}

    def add(kind, a, b, c, error):
        fits[kind] = Response(kind, a, b, c, *bounds, 1 - error / total, (error / len(x)) ** 0.5)

    # Peaks are strictly positive and increasing. Keep at least one residual
    # degree of freedom for nonlinear fits. Two points can only support a line.
    if x.min() > 0 and sse > 1e-12 * total:
        for kind, minimum in (("log", 3), ("saturation", 4)):
            if len(x) >= minimum and (params := curved_parameters(x, y, kind)):
                add(kind, *params)
    add("linear", intercept, slope, None, sse)
    return fits
