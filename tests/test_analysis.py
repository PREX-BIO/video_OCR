import json

import numpy as np
import pytest

from grip_analysis.alignment import board_time, match, quality
from grip_analysis.demo import DemoMovie, create_demo, display
from grip_analysis.domain import Analysis, Reading, Run, Sync
from grip_analysis.ocr import Observation, candidates, decode_lcd
from grip_analysis.video import Movie, analyze, boundaries, thumbnails


def test_demo_stream_and_led_edges(store):
    run = create_demo(store)
    samples = store.samples(run.run_id)
    data = store.load(run.run_id)
    assert run.complete and run.synthetic and run.count == len(samples) == 500
    assert run.led_us == 10_000_000 and samples[-1].elapsed_us == 9_980_012
    assert (data.sync.t_on, data.sync.t_off) == (2, 12)
    movie = DemoMovie()
    for index, on in [(119, False), (120, True), (719, True), (720, False)]:
        assert (movie.at(index)[40, 50, 0] == 255) == on
    assert len(data.readings) == 33
    assert all(movie.kg(r.frame) == r.kg for r in data.readings)


def test_measured_led_length_scales_video_time():
    run = Run(None, led_us=10_001_500)
    sync = Sync(2, 12, 100)
    assert board_time(run, sync, 7) == pytest.approx((5000.75, 4900.75))
    assert board_time(run, sync, 12) == pytest.approx((10001.5, 9901.5))


def test_match_and_edits(store):
    run = create_demo(store)
    data = store.load(run.run_id)
    samples = store.samples(run.run_id)

    def pairs():
        return match(run, samples, data)

    p = pairs()[16]
    assert p.t_read == 7.1
    assert p.t_led_ms == pytest.approx(5100)
    assert p.t_adc_ms == pytest.approx(5000)
    assert p.window == "640 641 642 644 643"
    assert p.count == 5 and p.adc == 642 and p.approved_kg == 3.0
    data.change(p.reading_id, "correct", 3.11)
    assert not pairs()[17].peak and not pairs()[18].peak
    data.change(p.reading_id, "exclude")
    assert pairs()[17].peak and not pairs()[16].approved
    data.change(p.reading_id, "restore")
    assert pairs()[16].approved_kg == 3.11
    for _ in range(3):
        store.save(run.run_id, data)
    assert len(store.revisions(run.run_id)) == 4 and not list(store.training.iterdir())
    assert store.active()["model_id"] is None
    assert store.load(run.run_id, "r000001").readings[16].kg == 3
    assert store.load(run.run_id).edits == data.edits
    data.sync.lag_ms = None
    assert "미확정" in pairs()[16].reason
    data.sync.lag_ms = 0
    assert not pairs()[16].reason and pairs()[16].adc != 642
    assert data.readings[16].kg == 3.0
    data.sync.t_on = None
    assert pairs()[16].adc is None and board_time(run, data.sync, 7.1) == (None, None)


@pytest.mark.parametrize(
    "values,warning",
    [
        ([2, 3], "부족"),
        ([1, 2, 1023], "포화"),
        ([20, 18, 16], "하강"),
        ([4, 40, 70], "과변동"),
        ([3, 3, 3], "유지"),
    ],
)
def test_quality(values, warning):
    assert any(warning in w for w in quality(values))


def test_missing_time_and_range():
    a = Analysis(Sync(2, 12, 100), [Reading(1, 1, 1)])
    assert match(Run(None), [], a)[0].adc is None
    from grip_analysis.domain import Sample

    assert "범위 밖" in match(Run(None, led_us=10_000_000), [Sample(0, 12, 0)], a)[0].reason


def test_seven_segments_and_decimal():
    for kg in [0, 0.1, 1.23, 4.56, 7.89, 10.20]:
        image = display(kg)
        d = image.shape[1] // 90
        r = decode_lcd(image, d)
        assert r.kg == kg and len(r.contrasts) == d
        assert all(len(v) == 7 for v in r.contrasts)
        image[149:159, -190:-181] = [212, 241, 231]
        assert decode_lcd(image, d).kg is None


def test_refresh_and_ghost():
    ts = [i / 60 + (i % 3) * 0.001 for i in range(155)]
    values = [
        0.1,
        0.2,
        0.3,
        0.4,
        0.4,
        0.4,
        0.5,
        0.6,
        0.7,
        1.2,
        1.25,
        2.5,
        3.0,
        4.0,
        5.0,
        6.05,
        6.25,
        6.3,
        6.3,
    ]
    obs = [Observation(values[min(int(t / 0.131), len(values) - 1)], 1, [], []) for t in ts]
    i = min(range(len(ts)), key=lambda k: abs(ts[k] - 0.131 * 16))
    obs[i] = Observation(6.85, 1, [], [])
    readings, _phase, period = candidates(ts, obs)
    assert period == pytest.approx(0.131, abs=0.004)
    clear = [r.kg for r in readings if not r.warning]
    assert 6.85 not in clear and 6.25 in clear and clear.count(0.4) == 1
    for r in readings:
        info = json.loads(r.evidence)
        nearest = min(range(len(ts)), key=lambda k: abs(ts[k] - info["target"]))
        assert info["nearest"] == nearest
        assert r.t_read == ts[r.frame]


def test_led_ambiguous():
    assert boundaries([0, 1, 2, 3, 4], [5] * 5) == (None, None)
    assert boundaries(list(range(7)), [0, 100, 100, 0, 100, 100, 0]) == (None, None)


def test_pts_video(clip):
    m = Movie.open(clip)
    assert len(m.times) == 60 and m.times[0] == 0 and len(set(np.round(np.diff(m.times), 4))) > 1
    assert m.at(3, 90).shape == (440, 240, 3)
    sync = Sync(lcd=[[40, 40], [400, 40], [400, 200], [40, 200]], led=[[9, 8], [23, 24]])
    a = analyze(m, sync)
    assert a.sync.t_on == pytest.approx((m.times[5] + m.times[6]) / 2)
    assert a.sync.t_off == pytest.approx((m.times[54] + m.times[55]) / 2)
    assert [r.kg for r in a.readings] == [0, 0.1, 0.3, 0.5, 1.0, 1.5, 1.7]
    assert set(thumbnails(m, sync, 14)) == {-2, -1, 0, 1, 2}
    assert all(p.adc is None for p in match(Run(None, status="video_only"), [], a))
