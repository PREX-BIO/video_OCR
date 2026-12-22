"""A board-clock series, independent of the slower, peak-holding LCD updates."""

import csv
import json
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from .alignment import WINDOW_MS
from .domain import Run, Sample, Sync
from .protocol import ADC_MAX
from .single_export import equation_details
from .single_fit import MAX_KG, Response, bounded_kg
from .single_run import Curve

STATUS = {
    "in_range": "실측 범위 안",
    "extrapolated": "외삽",
    "outside_display": f"{MAX_KG:g} kgf 초과",
    "undefined": "역산 불가",
}


@dataclass(frozen=True)
class SeriesPoint:
    index: int
    elapsed_us: int
    adc: int
    estimated_kgf: float | None
    status: str


def estimate_series(samples: tuple[Sample, ...], fit: Response) -> tuple[SeriesPoint, ...]:
    points = []
    for s in samples:
        value = fit.kg(s.adc)
        points.append(
            SeriesPoint(s.index, s.elapsed_us, s.adc, bounded_kg(value), fit.status(value, s.adc))
        )
    return tuple(points)


def export_series(
    path: Path,
    run: Run,
    version: str,
    sync: Sync,
    curve: Curve,
    fit: Response,
    points: tuple[SeriesPoint, ...],
) -> tuple[Path, Path]:
    """Save the previewed rows and their calculation details as a new pair of files."""
    if path.suffix.lower() != ".csv":
        path = path.with_name(path.name + ".csv")
    details = path.with_suffix(".json")
    metadata = {
        "csv": path.name,
        "run_id": run.run_id,
        "version": version,
        "synthetic": run.synthetic,
        "run_status": run.status,
        "sample_count": len(points),
        "time_origin": "LED on",
        "time_source": "Arduino elapsed_us",
        "led_us": run.led_us,
        "confirmed": sync.confirmed,
        "lag_ms": sync.lag_ms,
        "applied_lag_ms": sync.lag_ms or 0,
        "force_unit": "kgf",
        "force_limits": [0, MAX_KG],
        "adc_limits": [0, ADC_MAX],
        "estimated_kgf": "각 표본의 원본 ADC를 선택한 연속 회귀식으로 역산한 추정값",
        "status": STATUS,
        "counts": Counter(p.status for p in points),
        "equation": equation_details(curve, fit),
        "fit_metrics": "R²와 RMSE는 반올림 전 회귀식 기준",
        "peak_window_ms_each_side": WINDOW_MS,
        "lcd_peaks": [
            {
                "reading_id": p.reading_id,
                "t_adc_ms": p.t_adc_ms,
                "approved_kgf": p.kg,
                "median_adc": p.adc,
                "estimated_adc": fit.adc(p.kg) if not p.reason and p.kg <= MAX_KG else None,
                "excluded_reason": p.reason,
            }
            for p in curve.points
        ],
    }
    # Never overwrite either file. Roll back only files created by this invocation.
    with ExitStack() as rollback:
        with path.open("x", encoding="utf-8-sig", newline="") as csv_file:
            rollback.callback(path.unlink, missing_ok=True)
            with details.open("x", encoding="utf-8") as json_file:
                rollback.callback(details.unlink, missing_ok=True)
                json.dump(metadata, json_file, ensure_ascii=False, indent=2, allow_nan=False)
                json_file.write("\n")
            writer = csv.writer(csv_file)
            writer.writerow(("index", "elapsed_us", "elapsed_s", "adc", "estimated_kgf", "status"))
            for p in points:
                force = "" if p.estimated_kgf is None else f"{p.estimated_kgf:.12g}"
                writer.writerow(
                    (p.index, p.elapsed_us, f"{p.elapsed_us / 1e6:.6f}", p.adc, force, p.status)
                )
        rollback.pop_all()
    return path, details
