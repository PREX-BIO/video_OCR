import importlib.util
import subprocess
import sys
from pathlib import Path
from time import monotonic

import pytest

from grip_analysis import torch_batch
from grip_analysis.preview import predict
from grip_analysis.torch_batch import MLUnavailable, fit_many

SETTINGS = {"ml": {"epochs": 20, "lr": 0.02, "seed": 17}}
FOLD = [(100, 0.5, 1), (200, 1.0, 3)]


def track_worker(monkeypatch, script=None):
    children = []
    popen = subprocess.Popen

    def launch(command, **kwargs):
        worker = Path(torch_batch.__file__).with_name("ml_worker.py")
        assert command == [sys.executable, "-I", str(worker)] and worker.is_file()
        if script:
            command = [sys.executable, "-I", "-c", script]
        children.append(popen(command, **kwargs))
        return children[-1]

    monkeypatch.setattr(torch_batch.subprocess, "Popen", launch)
    return children


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="ml 선택 환경 전용")
def test_independent_folds_share_one_worker(monkeypatch):
    children = track_worker(monkeypatch)
    other = [(300, 3.1, 1), (800, 8.3, 1)]
    a, b, repeat = fit_many([FOLD, other, FOLD], SETTINGS)
    assert len(children) == 1 and children[0].returncode == 0
    assert a == repeat and a["layers"] != b["layers"]
    assert a["center"] == 175 and b["center"] == 550
    assert predict(a, 150) is not None and predict(b, 150) is None


def test_cancel_terminates_worker(monkeypatch):
    children = track_worker(monkeypatch, "import time; time.sleep(30)")
    with pytest.raises(InterruptedError, match="중단"):
        fit_many([FOLD], SETTINGS, stop=lambda: bool(children))
    assert len(children) == 1 and children[0].poll() is not None


def test_slow_start_and_large_request(monkeypatch):
    track_worker(monkeypatch, "import sys,time; time.sleep(0.35); print(sys.stdin.read())")
    payload = [{"numbers": list(range(750))} for _ in range(21)]
    deadline = monotonic() + 5
    assert torch_batch._worker(payload, stop=lambda: monotonic() > deadline) == payload


@pytest.mark.parametrize(
    ("script", "message"),
    [
        ("import sys; sys.exit('worker failed')", "worker failed"),
        ("print('[]')", "개수"),
        ("print('[{}]')", "재현 검증"),
    ],
)
def test_bad_worker_result(monkeypatch, script, message):
    track_worker(monkeypatch, script)
    with pytest.raises(MLUnavailable, match=message):
        fit_many([FOLD], SETTINGS)
