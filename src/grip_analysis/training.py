"""Explicit batch training from immutable revisions and run-grouped evaluation."""

import csv
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

from .alignment import WINDOW_MS, match
from .domain import now
from .preview import predict
from .receiver import Decoder
from .storage import sync_file, write_json


class MLUnavailable(RuntimeError):
    pass


def collect(store, selection):
    groups, skipped = {}, {}
    conditions = None
    seen = set()
    for run_id, revision in selection:
        if run_id in seen:
            raise ValueError("회차마다 분석 버전 하나만 선택하세요.")
        seen.add(run_id)
        run = store.run(run_id)
        if not run.training_candidate or not revision:
            skipped[run_id] = "측정 규격·완료 상태·분석 버전 확인 필요"
            continue
        analysis = store.load(run_id, revision)
        sync = analysis.sync
        if not (sync.confirmed and sync.aligned(run) and sync.video and sync.lag_ms is not None):
            skipped[run_id] = "영상·지연·정렬 검토 필요"
            continue
        try:
            raw = store.folder(run_id) / "raw"
            samples = store.samples(run_id)
            decoder = Decoder(run.transfer_id)
            decoder.feed((raw / "serial.bin").read_bytes(), lambda _: None)
            if (
                not (raw / "adc.csv").is_file()
                or not decoder.done
                or decoder.error
                or decoder.samples != samples
                or decoder.led_us != run.led_us
                or decoder.crc != run.crc
                or decoder.max_late != run.max_late_us
                or decoder.needs_review
            ):
                raise ValueError("원본 검증 실패")
        except (OSError, TypeError, ValueError):
            skipped[run_id] = "원본 무결성 오류"
            continue
        # Rebuild from OCR and edits only, never read preview.csv as labels.
        pairs = match(run, samples, analysis)
        points = []
        for p in pairs:
            if p.peak and p.approved and not p.reason and p.source == "lcd":
                if points and p.adc <= points[-1]["adc"]:
                    continue
                points.append({"id": p.reading_id, "adc": p.adc, "kg": p.approved_kg})
        if not points:
            skipped[run_id] = "승인된 상승점 없음"
            continue
        if conditions is not None and conditions != run.conditions:
            raise ValueError("센서·저항·전원·장착 조건이 같은 회차만 선택하세요.")
        conditions = run.conditions
        groups[run_id] = {
            "revision": revision,
            "points": points,
            "excluded": len(pairs) - len(points),
            "sync": asdict(sync),
        }
    if len(groups) < 2:
        raise ValueError(f"자료 부족 · 학습 가능 {len(groups)}회 / 보류 {len(skipped)}회")
    return groups, skipped, asdict(conditions)


def split(groups):
    ids = sorted(groups)
    test = ids.pop()
    validation = [ids.pop()] if len(ids) > 1 else []
    return {"train": ids, "validation": validation, "test": [test]}


def rows(groups, ids):
    for run_id in ids:
        points = groups[run_id]["points"]
        for p in points:
            yield p["adc"], p["kg"], 1 / len(points)


def fit(kind, data, settings):
    from sklearn.isotonic import IsotonicRegression

    x, y, w = np.array(data, dtype=float).T
    low, high = float(x.min()), float(x.max())
    if low == high:
        raise ValueError("학습 ADC 범위가 부족합니다.")
    model = {"kind": kind, "low": low, "high": high}
    if kind == "isotonic":
        estimator = IsotonicRegression().fit(x, y, sample_weight=w)
        model.update(x=estimator.X_thresholds_.tolist(), y=estimator.y_thresholds_.tolist())
    elif kind == "linear":
        levels, idx = np.unique(x, return_inverse=True)
        means = np.bincount(idx, weights=y * w) / np.bincount(idx, weights=w)
        model.update(x=levels.tolist(), y=means.tolist())
    elif kind == "torch":
        center = float(np.average(x, weights=w))
        scale = float(np.sqrt(np.average((x - center) ** 2, weights=w)))
        payload = dict(
            x=((x - center) / scale).tolist(), y=y.tolist(), w=w.tolist(), **settings["ml"]
        )
        worker = subprocess.run(
            [sys.executable, "-I", str(Path(__file__).with_name("ml_worker.py"))],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            check=False,
            timeout=300,
        )
        if worker.returncode:
            raise MLUnavailable("PyTorch 실행 실패 · " + worker.stderr.strip()[-400:])
        weights = json.loads(worker.stdout)
        reference = weights.pop("reference")
        model.update(center=center, scale=scale, **weights)
        np.testing.assert_allclose([predict(model, v) for v in x], reference, atol=1e-4, rtol=1e-5)
    else:
        raise ValueError("지원하지 않는 모델")
    return model


def evaluate(model, data):
    errors = []
    for adc, kg, weight in data:
        value = predict(model, adc)
        if value is not None:
            errors.append(abs(value - kg))
    return {
        "mae": float(np.mean(errors)) if errors else None,
        "max": max(errors, default=None),
        "coverage": len(errors) / len(data) if data else 0,
        "evaluated": len(errors),
        "total": len(data),
    }


def train(store, selection, ml=False):
    groups, skipped, conditions = collect(store, selection)
    partition = split(groups)
    settings = {
        "window_ms": WINDOW_MS,
        "feature": "median",
        "weight": "equal_run",
        "ml": {"epochs": 400, "lr": 0.02, "seed": 17} if ml else None,
    }
    train_rows = list(rows(groups, partition["train"]))
    validation = list(rows(groups, partition["validation"]))
    options = ["isotonic", "linear"] + (["torch"] if ml else [])
    candidates = {k: fit(k, train_rows, settings) for k in options}
    scores = {k: evaluate(v, validation) for k, v in candidates.items()}
    ranked = [k for k in options if scores[k]["mae"] is not None]
    winner = min(ranked, key=lambda k: scores[k]["mae"]) if ranked else "isotonic"
    # No access to held-out outcomes until the winning model is fixed.
    chosen = candidates[winner]
    final = evaluate(chosen, list(rows(groups, partition["test"])))
    training_id, model_id = uuid4().hex, uuid4().hex
    manifest = {
        "training_id": training_id,
        "model_id": model_id,
        "created": now(),
        "selection": selection,
        "groups": groups,
        "skipped": skipped,
        "split": partition,
        "conditions": conditions,
        "settings": settings,
    }
    snapshot = {
        "training_id": training_id,
        "model_id": model_id,
        "created": manifest["created"],
        "conditions": conditions,
        "settings": settings,
        "model": chosen,
    }
    metrics = {
        "validation": scores,
        "winner": winner,
        "test": final,
        "status": "독립 평가" if ranked and final["evaluated"] else "자료 부족",
    }
    # Stage outside both version lists. The model is published last so every
    # visible model already has a complete manifest and calibration table.
    with TemporaryDirectory(dir=store.root, prefix=".training-") as stage:
        manifest_dir = Path(stage) / "training"
        model_dir = Path(stage) / "model"
        manifest_dir.mkdir()
        model_dir.mkdir()
        write_json(manifest_dir / "manifest.json", manifest)
        write_json(model_dir / "candidates.json", candidates)
        write_json(model_dir / "model.json", snapshot)
        write_json(model_dir / "metrics.json", metrics)
        with (model_dir / "calibration.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["adc", *options])
            for adc in np.arange(chosen["low"], chosen["high"] + 0.1, 0.5):
                writer.writerow([adc, *[predict(v, adc) for v in candidates.values()]])
            sync_file(handle)
        published = manifest_dir.rename(store.training / training_id)
        try:
            model_dir.rename(store.models / model_id)
        except OSError:
            published.rename(manifest_dir)
            raise
    return model_id
