"""Log calibration using the training fold's weighted ADC residuals."""

import numpy as np

from .protocol import ADC_MAX
from .single_fit import curved_parameters, log_force


def fit_log(data):
    """Fit ADC = b log(1 + kgf/c) to (ADC, kgf, weight) observations."""
    points = np.asarray(data, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("로그 회귀에 유효한 ADC·kgf·가중치가 필요합니다.")
    adc, kg, weights = points.T
    if np.any((adc < 0) | (adc > ADC_MAX) | (kg < 0) | (weights <= 0)):
        raise ValueError("로그 회귀 측정값 범위 또는 가중치를 확인하세요.")

    # At zero force the fitted ADC is always zero, so these observations add
    # only a constant to the objective. Keep them for ADC range checks.
    positive = kg > 0
    x, y, w = kg[positive], adc[positive], weights[positive]
    if len(x) < 2 or x.min() == x.max() or y.min() == y.max():
        raise ValueError("로그 회귀에 서로 다른 양의 힘과 ADC 값이 필요합니다.")
    try:
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            dx, dy = x - np.average(x, weights=w), y - np.average(y, weights=w)
            if np.sum(w * dx * dy) <= 0:
                raise ValueError("로그 회귀에 힘과 ADC가 함께 증가하는 자료가 필요합니다.")
            params = curved_parameters(x, y, "log", w)
    except FloatingPointError as exc:
        raise ValueError("로그 회귀의 계수 범위를 확인하세요.") from exc
    if params is None:
        raise ValueError("이 학습 자료에서 로그 회귀의 곡률을 결정할 수 없습니다.")
    _, b, c, _ = params
    low, high = float(adc.min()), float(adc.max())
    if log_force(high, b, c) is None:
        raise ValueError("학습 ADC 범위에서 로그 역함수를 계산할 수 없습니다.")
    return {"kind": "log", "low": low, "high": high, "b": b, "c": c}
