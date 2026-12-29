"""Compare a recorded synthetic run to a saved time-dependent calibration."""

import csv
from dataclasses import asdict
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QFileDialog

from grip_analysis.domain import Analysis, Reading, Run, Sync
from grip_analysis.single_compare import comparison, compatible_models
from grip_analysis.single_run import build_curve
from grip_analysis.single_ui import SingleRun
from grip_analysis.storage import write_json


@pytest.fixture
def recording(store, condition):
    run = Run(condition, status="complete", complete=True, count=500, led_us=10_000_000)
    raw = store.create(run)
    (raw / "adc.csv").write_text(
        "index,elapsed_us,adc\n" + "".join(f"{i},{i * 20000 + 5},{i + 100}\n" for i in range(500))
    )
    data = Analysis(
        Sync(1, 11), [Reading(i, 1 + t, t) for i, t in enumerate((0.2, 1.0, 2.0, 3.0, 4.0))]
    )
    for reading in data.readings:
        data.change(reading.reading_id, "approve")
    store.save(run.run_id, data)
    # Output only the newest normalized sample. The board is 5 µs late, so at
    # 1.0 s the last available ADC is 149 even though the centered median is 150.
    snapshot = {
        "model_id": "history",
        "created": "2026-01-01",
        "settings": {"window_ms": 50, "feature": "median", "history_length": 15},
        "conditions": asdict(condition),
        "model": {
            "kind": "torch_history",
            "low": 100,
            "high": 250,
            "center": [100.0] * 16,
            "scale": [50.0] * 16,
            "layers": [[[[0] * 15 + [1]], [0.0]]],
        },
    }
    folder = store.models / "history"
    folder.mkdir()
    write_json(folder / "model.json", snapshot)
    return run, data, snapshot


def test_temporal_comparison_uses_real_board_timing_and_rejects_bad_models(store, recording):
    run, data, snapshot = recording
    curve = build_curve(run, store.samples(run.run_id), data)
    assert compatible_models(store, run) == [snapshot]
    score = comparison(store, run, curve, snapshot)
    assert score.predictions == (None, 0.98, 1.98, 2.98, None)
    assert (score.count, score.total) == (3, 5)
    assert score.mae == pytest.approx(0.02)
    snapshot["model"]["layers"][0][0][0].pop()
    write_json(store.models / "history" / "model.json", snapshot)
    assert not compatible_models(store, run)


def test_history_markers_real_lookup_and_export(qtbot, store, recording, tmp_path, monkeypatch):
    run, _, _ = recording
    page = SingleRun(SimpleNamespace(run=None, store=store, message=lambda text: None))
    qtbot.addWidget(page)
    page.refresh([run])
    page.compare_box.setCurrentIndex(page.compare_box.findData("history"))
    assert page.score.count == 3
    assert page.table.topLevelItem(0).text(4) == "—"
    item = page.table.topLevelItem(1)
    assert item.text(4) == "0.98"
    assert page.plot.ax.collections[-1].get_offsets().tolist() == [
        [0.98, 150],
        [1.98, 200],
        [2.98, 250],
    ]
    assert all(line.get_linestyle() != "-." for line in page.plot.ax.lines)
    page.table.itemClicked.emit(item, 0)
    assert "0.98 kgf" in page.previous.text()
    page.lookup_adc(150)
    assert "판독 행" in page.previous.text()
    path = tmp_path / "comparison.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(path), ""))
    page.export()
    with path.open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["model_kg"] for r in rows if r["row_type"] == "peak"] == [
        "",
        "0.98",
        "1.98",
        "2.98",
        "",
    ]
    assert not any(r["model_kg"] for r in rows if r["row_type"] != "peak")
