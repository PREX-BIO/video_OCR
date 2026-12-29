"""Export an exploratory table on request, outside the active calibration store."""

import csv

from .preview import predict
from .protocol import ADC_MAX
from .single_compare import predict_point
from .single_fit import MAX_KG, bounded_kg, fit_responses


def equation_details(curve, fit):
    inverse_mae, inverse_count = fit.inverse_error(curve)
    return {
        "fit_kind": fit.kind,
        "fit_a": fit.a,
        "fit_b": fit.b,
        "fit_c": fit.c,
        "formula": fit.formula,
        "inverse_formula": fit.inverse_formula,
        "adc_rounding": "half_up",
        "r2": fit.r2,
        "rmse_adc": fit.rmse,
        "inverse_mae_kg": inverse_mae,
        "inverse_count": inverse_count,
        "used_count": len(curve.used),
        "low_kg": fit.low_kg,
        "high_kg": fit.high_kg,
        "low_adc": fit.low_adc,
        "high_adc": fit.high_adc,
    }


def export_curve(path, run, version, sync, curve, snapshot=None, fit=None, *, samples=()):
    """Export observations and both directions of the selected equation."""
    if fit is None:
        fit = next(iter(fit_responses(curve).values()))
    equation = equation_details(curve, fit)

    def number(value):
        return "" if value is None else f"{value:.12g}"

    def row(kind, adc=None, point=None, curve_kg=None):
        data = {
            "run_id": run.run_id,
            "version": version,
            "lag_ms": sync.lag_ms,
            "confirmed": sync.confirmed,
            "row_type": kind,
            "adc": adc,
            "curve_kg": curve_kg,
            "comparison_model": snapshot["model_id"] if snapshot else "",
            "pearson_r": number(curve.r),
            **equation,
        }
        if point:
            data.update(
                reading_id=point.reading_id,
                approved_kg=point.kg,
                excluded_reason=point.reason,
                t_adc_ms=number(point.t_adc_ms),
            )
            if point.reason:
                return data
        if adc is not None:
            raw = fit.kg(adc)
            estimate = bounded_kg(raw)
            data["single_kg"] = number(estimate)
            data["inverse_status"] = fit.status(raw, adc)
            if snapshot:
                model = snapshot["model"]
                previous = bounded_kg(
                    predict_point(model, point, samples) if point else predict(model, adc)
                )
                data["model_kg"] = number(previous)
                if estimate is not None and previous is not None:
                    data["single_minus_model_kg"] = number(estimate - previous)
        kg = point.kg if point else curve_kg
        if kg is not None:
            fitted = fit.adc(kg)
            data["fitted_adc"] = fitted
            data["forward_status"] = fit.status(kg, fitted)
            if point and fitted is not None:
                data["residual_adc"] = number(point.adc - fitted)
        return data

    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            [
                "run_id",
                "version",
                "lag_ms",
                "confirmed",
                "row_type",
                "reading_id",
                "t_adc_ms",
                "adc",
                "approved_kg",
                "excluded_reason",
                "single_kg",
                "comparison_model",
                "model_kg",
                "single_minus_model_kg",
                "pearson_r",
                *equation,
                "curve_kg",
                "fitted_adc",
                "residual_adc",
                "forward_status",
                "inverse_status",
            ],
        )
        writer.writeheader()
        writer.writerows(row("peak", p.adc, p) for p in curve.points)
        # Preserve fractional window medians alongside every integer board code.
        grid = set(range(ADC_MAX + 1)).union(p.adc for p in curve.points)
        writer.writerows(row("lookup", adc) for adc in sorted(grid))
        # Integer hundredths prevent floating-point drift at grid boundaries.
        for hundredths in range(0, round(MAX_KG * 100), 5):
            writer.writerow(row("curve", curve_kg=hundredths / 100))
        writer.writerow(row("curve", curve_kg=MAX_KG))
