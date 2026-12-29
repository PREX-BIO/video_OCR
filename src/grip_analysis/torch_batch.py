"""Train independent folds in one isolated process without importing torch in Qt."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from time import monotonic

import numpy as np

from .preview import HISTORY_COUNT, adc_cell, predict


class MLUnavailable(RuntimeError):
    pass


def _ordered_head(adc):
    """Linear interpolation at both edges of each cell, using this fold only."""
    # Keep a small number of knots and allocate more resolution to dense ADC regions.
    levels = np.unique(adc)
    knots = np.quantile(levels, np.linspace(0, 1, min(13, len(levels))), method="nearest")
    edges = np.array([adc_cell(a) for a in adc])
    basis = np.stack([np.interp(edges, knots, col) for col in np.eye(len(knots))], axis=-1)
    return knots.tolist(), basis.tolist()


def _worker(payloads, stop):
    message = json.dumps(payloads, allow_nan=False).encode()
    try:
        worker = subprocess.Popen(
            [sys.executable, "-I", str(Path(__file__).with_name("ml_worker.py"))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except OSError as exc:
        raise MLUnavailable(f"PyTorch 실행 실패 · {exc}") from exc

    with worker, ThreadPoolExecutor(max_workers=1) as pool:
        deadline = monotonic() + 300
        try:
            # Keep one communicate call alive. Retrying it on a timeout can leave
            # a large stdin payload partially written when the worker starts slowly.
            io = pool.submit(worker.communicate, message)
            while not io.done():
                if stop and stop():
                    raise InterruptedError("학습 중단")
                if monotonic() >= deadline:
                    raise MLUnavailable("PyTorch 학습 제한 시간 초과")
                wait([io], timeout=0.25)
            stdout, stderr = io.result()
        finally:
            if worker.poll() is None:
                worker.kill()
    if worker.returncode:
        detail = stderr.decode(errors="replace").strip()[-400:] or f"종료 코드 {worker.returncode}"
        raise MLUnavailable(f"PyTorch 실행 실패 · {detail}")
    try:
        results = json.loads(stdout)
    except ValueError as exc:
        raise MLUnavailable("PyTorch 학습 결과를 읽을 수 없습니다.") from exc
    if not isinstance(results, list) or len(results) != len(payloads):
        raise MLUnavailable("PyTorch 학습 결과 개수가 일치하지 않습니다.")
    return results


def fit_many(datasets, settings, stop=None):
    """One isolated worker for scalar and history models, one scaler per training fold."""
    payloads, models, inputs = [], [], []
    for data in datasets:
        if stop and stop():
            raise InterruptedError("학습 중단")
        features, y, w = zip(*data, strict=True)
        x = np.asarray(features, dtype=float)
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2 or x.shape[1] not in (1, 1 + HISTORY_COUNT) or not np.isfinite(x).all():
            raise ValueError("학습 입력 ADC 또는 시계열 길이를 확인하세요.")
        low, high = float(x[:, 0].min()), float(x[:, 0].max())
        if low == high:
            raise ValueError("학습 ADC 범위가 부족합니다.")
        center = np.average(x, weights=w, axis=0)
        scale = np.sqrt(np.average((x - center) ** 2, weights=w, axis=0))
        # A constant lag column carries no information for this fold.
        scale[np.ptp(x, axis=0) == 0] = 1.0
        history = x.shape[1] > 1
        inputs.append(x)
        models.append(
            {
                "kind": "torch_history" if history else "torch",
                "low": low,
                "high": high,
                "center": center.tolist() if history else float(center[0]),
                "scale": scale.tolist() if history else float(scale[0]),
            }
        )
        payload = dict(x=((x - center) / scale).tolist(), y=y, w=w, **settings["ml"])
        if history and settings.get("monotone"):
            knots, payload["cells"] = _ordered_head(x[:, 0])
            models[-1]["ordered_curve"] = {"x": knots}
        payloads.append(payload)
    if not payloads:
        return []
    results = _worker(payloads, stop)
    for model, x, result in zip(models, inputs, results, strict=True):
        if stop and stop():
            raise InterruptedError("학습 중단")
        try:
            model.update(layers=result["layers"], torch_version=result["torch_version"])
            if "ordered_curve" in model:
                curve = model["ordered_curve"]
                force = np.asarray(result["force_knots"], dtype=float)
                if (
                    force.shape != (len(curve["x"]),)
                    or not np.isfinite(force).all()
                    or force[0] < 0
                    or np.any(np.diff(force) < 0)
                ):
                    raise ValueError("시계열 단조 제약 검증 실패")
                curve["y"] = force.tolist()
            expected = [predict(model, v[0], v[1:] if len(v) > 1 else None) for v in x]
            np.testing.assert_allclose(expected, result["reference"], atol=1e-4, rtol=1e-5)
        except (AssertionError, KeyError, TypeError, ValueError, IndexError) as exc:
            raise MLUnavailable("PyTorch 보정식 재현 검증 실패") from exc
    return models
