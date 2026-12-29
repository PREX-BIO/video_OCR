"""Time-aware inference on synthetic 50 Hz streams. No fitting or device access."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from grip_analysis.alignment import match
from grip_analysis.domain import Analysis, Reading, Run, Sample, Sync
from grip_analysis.preview import estimate, history_at, live, predict, predict_at, previews
from grip_analysis.storage import write_json


def network():
    # Output = normalized median + (newest - oldest) / 100.
    return {
        "kind": "torch_history",
        "low": 200,
        "high": 500,
        "center": [100.0] * 16,
        "scale": [100.0] * 16,
        "layers": [[[[1, -1, *([0] * 13), 1]], [0.0]]],
    }


def snapshot(condition):
    return {
        "model_id": "history",
        "model": network(),
        "conditions": asdict(condition),
        "settings": {"window_ms": 50},
    }


def stream():
    return [Sample(i, i * 20000 + 8, 100 if i < 6 else 300) for i in range(50)]


def test_history_lookup_uses_board_time_and_rejects_gaps():
    samples = [Sample(i, 20000 * i + 90, 400 + i) for i in range(24)]
    assert history_at(samples, 280) is None
    assert history_at(samples, 280.09) == list(range(400, 415))
    assert history_at(samples, 300) == list(range(400, 415))
    assert history_at(samples, 300.09) == list(range(401, 416))
    assert history_at(samples, 700) is None
    assert history_at(samples, None) is None
    assert history_at(samples, float("nan")) is None
    assert history_at(samples[:5] + samples[6:], 400) is None
    samples[8] = replace(samples[8], elapsed_us=170000)
    assert history_at(samples, 400) is None


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [100] * 14,
        [100] * 16,
        [[100] * 15],
        [0] * 14 + [1024],
        [0] * 14 + [-1],
        [float("nan")] * 15,
        ["invalid"] * 15,
    ],
)
def test_temporal_prediction_requires_valid_context(bad):
    assert predict(network(), 300, bad) is None


def test_range_normalization_and_context_are_independent():
    model = network()
    history = np.arange(100, 115)
    assert predict(model, 300, history) == pytest.approx(2.14)
    assert predict(model, 300, history[::-1]) == pytest.approx(1.86)
    assert predict(model, 300) is None
    assert predict(model, None, history) is None
    assert predict(model, 501, history) is None
    assert predict({**model, "scale": [0] * 16}, 300, history) is None
    assert predict({**model, "center": [0]}, 300, history) is None
    legacy = {
        "kind": "torch",
        "low": 100,
        "high": 400,
        "center": 100,
        "scale": 100,
        "layers": [[[[1]], [0]]],
    }
    assert predict(legacy, 300) == predict(legacy, 300, history) == 2


def test_live_matches_offline_and_waits_for_right_side_of_window(condition):
    snap = snapshot(condition)
    samples = stream()
    # 330.008 ms of input needed before the 280.008 ms center becomes usable.
    assert live(snap, condition, samples[:17]) is None
    assert live(snap, condition, samples[:18]) == 4
    assert live(snap, replace(condition, mount="other"), samples) is None
    assert estimate(snap, condition, 300) is None
    assert estimate(snap, condition, 300, history_at(samples, 310)) == 4
    assert predict_at(network(), samples, 260) == (300, None)
    assert predict_at(network(), samples, 310) == (300, 4.0)
    assert predict_at(network(), samples, 610) == (300, 2.0)
    for n in range(1, len(samples) + 1):
        earlier = samples[:n]
        center = earlier[-1].elapsed_us / 1000 - 50
        assert live(snap, condition, earlier) == predict_at(network(), samples, center)[1]


def test_preview_reopen_preserves_predictions_but_changed_time_recomputes(store, condition):
    run = Run(condition, status="complete", complete=True, model_id="history", led_us=10_000_000)
    raw = store.create(run)
    samples = stream()
    (raw / "adc.csv").write_text(
        "index,elapsed_us,adc\n" + "".join(f"{s.index},{s.elapsed_us},{s.adc}\n" for s in samples)
    )
    folder = store.models / run.model_id
    folder.mkdir()
    write_json(folder / "model.json", snapshot(condition))
    a = Analysis(Sync(1, 11, 0), [Reading(2, 1.26, 1.5), Reading(3, 1.31, 2.5)])
    revision = store.save(run.run_id, a)
    original = store.load_previews(run.run_id, revision)
    assert original[0].kg is None and "15개" in original[0].source
    assert original[1].kg == 4
    unchanged = match(run, samples, a)
    a.readings[1] = replace(a.readings[1], t_read=1.61)
    changed = match(run, samples, a)
    assert changed[1].adc == unchanged[1].adc == 300
    assert previews(store, run, changed, revision)[1].kg == 2
    (folder / "model.json").rename(folder / "moved.json")
    assert previews(store, run, unchanged, revision) == original
    assert previews(store, run, changed, revision)[1].kg is None
