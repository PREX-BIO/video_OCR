from copy import deepcopy
from dataclasses import FrozenInstanceError, replace

import pytest

from grip_analysis.demo import create_demo
from grip_analysis.domain import Analysis, Reading, Run, Sample, Sync
from grip_analysis.single_run import Point, build_curve


def recording(condition, *windows):
    run = Run(condition, complete=True, status="complete", count=500, led_us=10_000_000)
    data = Analysis(Sync(2, 12))
    adc = [64] * 500
    for i, values in enumerate(windows, 1):
        # Each reading has its own ±50 ms ADC window, sampled every 20 ms.
        if isinstance(values, int):
            values = range(values - 2, values + 3)
        adc[i * 25 - 2 : i * 25 + 3] = values
        reading = Reading(100 + i, 2 + i / 2, float(i))
        data.readings.append(reading)
        data.change(reading.reading_id, "auto_approve")
    samples = [Sample(i, i * 20_000, v) for i, v in enumerate(adc) if v is not None]
    return run, samples, data


def test_weighted_pooling_and_correlation_use_all_rising_observations(condition):
    run, samples, data = recording(condition, 100, 140, 130, 120, 120, 150)
    before = deepcopy((run, samples, data))
    curve = build_curve(run, samples, data)
    assert curve.points == curve.used
    assert [p.adc for p in curve.used] == [100, 140, 130, 120, 120, 150]
    assert curve.x == (100, 120, 130, 140, 150)
    # ADC 120 has two observations. Pool (4+5+3+2) / 4, not (4.5+3+2) / 3.
    assert curve.y == (1, 3.5, 3.5, 3.5, 6)
    assert curve.r == pytest.approx(0.5494209261)
    assert (run, samples, data) == before
    with pytest.raises(FrozenInstanceError):
        curve.r = 0
    with pytest.raises(FrozenInstanceError):
        curve.points[0].kg = 0


def test_duplicate_mean_and_linear_interpolation_do_not_extrapolate(condition):
    curve = build_curve(*recording(condition, 100, 100, 120))
    assert curve.x == (100, 120)
    assert curve.y == (1.5, 3)
    assert curve.predict(100) == 1.5
    assert curve.predict(105) == 1.875
    assert curve.predict(120) == 3
    for value in [99.99, 120.01, None, float("nan")]:
        assert curve.predict(value) is None


def test_quality_exclusions_remain_visible_even_when_timing_is_provisional(condition):
    run, samples, data = recording(
        condition,
        100,
        [202, 201, 200, 199, 198],
        [300] * 5,
        [0, 1, 2, 3, 4],
        [400, 410, 420, 430, 441],
        [None, 500, 501, None, None],
        600,
    )
    assert not data.sync.confirmed and data.sync.lag_ms is None
    curve = build_curve(run, samples, data)
    assert [p.reason for p in curve.points] == [
        "",
        "하강",
        "유지",
        "포화",
        "과변동",
        "표본 부족",
        "",
    ]
    assert curve.used == (Point("F101", 100, 1, t_adc_ms=500), Point("F107", 600, 7, t_adc_ms=3500))
    assert curve.r == pytest.approx(1)


def test_only_approved_lcd_peaks_and_current_corrections_contribute(condition):
    run, samples, data = recording(condition, 100, 110, 120, 130, 140, 150, 160, 170)
    data.change("F102", "exclude")
    data.change("F103", "unapprove")
    data.readings[3] = replace(data.readings[3], source="model")
    data.readings[4] = replace(data.readings[4], source="interpolation")
    data.change("F106", "correct", 7.25)
    # F107 is now below the corrected peak. Neither it nor repeated frames count.
    data.frames = [{"frame": i, "seconds": i / 60, "kg": 7.25} for i in range(300)]
    curve = build_curve(run, samples, data)
    assert curve.points == (
        Point("F101", 100, 1, t_adc_ms=500),
        Point("F106", 150, 7.25, t_adc_ms=3000),
        Point("F108", 170, 8, t_adc_ms=4000),
    )


def test_display_lag_shifts_the_matched_adc_windows(condition):
    run, samples, data = recording(condition, 230, 410)
    data.sync.lag_ms = 120
    data.readings = [replace(r, t_read=r.t_read + 0.12) for r in data.readings]
    curve = build_curve(run, samples, data)
    assert curve.x == (230, 410)
    assert [p.t_adc_ms for p in curve.used] == pytest.approx([500, 1000])


@pytest.mark.parametrize("windows", [(), (100,), (100, 100), (100, [200] * 5)])
def test_need_two_distinct_usable_adc_levels(condition, windows):
    with pytest.raises(ValueError, match="2개"):
        build_curve(*recording(condition, *windows))


def test_missing_alignment_or_capture_is_rejected(condition):
    run, samples, data = recording(condition, 120, 140)
    for status in ("video_only", "incomplete"):
        with pytest.raises(ValueError, match="ADC"):
            build_curve(replace(run, status=status, complete=False), samples, data)
    with pytest.raises(ValueError, match="ADC"):
        build_curve(run, [], data)
    data.sync.t_off = None
    with pytest.raises(ValueError, match="정렬"):
        build_curve(run, samples, data)


def test_demo_can_be_explored_without_saving_analysis_or_training(store):
    run = create_demo(store)
    before = store.revisions(run.run_id)
    curve = build_curve(run, store.samples(run.run_id), store.load(run.run_id))
    assert len(curve.x) > 1 and curve.predict(642) is not None
    assert store.revisions(run.run_id) == before
    assert not list(store.models.iterdir()) and not list(store.training.iterdir())
