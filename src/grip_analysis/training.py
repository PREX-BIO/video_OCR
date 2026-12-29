"""Explicit batch training from immutable revisions and run-grouped evaluation."""

import csv
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

from .alignment import WINDOW_MS, match
from .cross_validation import compare, evaluate, plan, rows, training_ids
from .domain import now
from .log_model import fit_log
from .preview import HISTORY_COUNT, history_at, predict
from .receiver import Decoder
from .storage import sync_file, write_json
from .torch_batch import MLUnavailable, fit_many

__all__ = ["MLUnavailable", "collect", "evaluate", "fit", "rows", "split", "train"]


def collect(store, selection, stop=None, *, history=False, history_excluded=None):
    groups, skipped = {}, {}
    conditions = None
    seen = set()
    for run_id, revision in selection:
        check_stop(stop)
        if run_id in seen:
            raise ValueError("회차마다 분석 버전 하나만 선택하세요.")
        seen.add(run_id)
        run = store.run(run_id)
        if not run.training_candidate or not revision:
            skipped[run_id] = "측정 규격·완료 상태·분석 버전 확인 필요"
            continue
        analysis = store.load(run_id, revision)
        sync = analysis.sync
        if not (sync.confirmed and sync.aligned(run) and sync.video):
            skipped[run_id] = "영상·정렬 검토 필요"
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
        # Keep the original unknown lag in the immutable revision and manifest.
        # Only the matching copy uses zero, so other quality flags still exclude a point.
        applied_lag = 0 if sync.lag_ms is None else sync.lag_ms
        pairs = match(run, samples, replace(analysis, sync=replace(sync, lag_ms=applied_lag)))
        points = []
        omitted = 0
        last_adc = None
        for p in pairs:
            if p.peak and p.approved and not p.reason and p.source == "lcd":
                if last_adc is not None and p.adc <= last_adc:
                    continue
                last_adc = p.adc
                point = {
                    "id": p.reading_id,
                    "adc": p.adc,
                    "kg": p.approved_kg,
                    "time_ms": p.t_adc_ms,
                }
                if history:
                    # Never pad early points or borrow context from a preceding run.
                    context = history_at(samples, p.t_adc_ms)
                    if context is None:
                        omitted += 1
                        continue
                    point["history"] = context
                points.append(point)
        if omitted and history_excluded is not None:
            history_excluded[run_id] = omitted
        if not points:
            skipped[run_id] = f"시계열 표본 부족 {omitted}점" if omitted else "승인된 상승점 없음"
            continue
        if conditions is not None and conditions != run.conditions:
            raise ValueError("센서·저항·전원·장착 조건이 같은 회차만 선택하세요.")
        conditions = run.conditions
        groups[run_id] = {
            "revision": revision,
            "points": points,
            "excluded": len(pairs) - len(points),
            "history_excluded": omitted,
            "sync": asdict(sync),
            "applied_lag_ms": applied_lag,
            "name": run.name,
        }
    if len(groups) < 2:
        raise ValueError(f"자료 부족 · 학습 가능 {len(groups)}회 / 보류 {len(skipped)}회")
    return groups, skipped, asdict(conditions)


def split(groups):
    ids = sorted(groups)
    test = ids.pop()
    validation = [ids.pop()] if len(ids) > 1 else []
    return {"train": ids, "validation": validation, "test": [test]}


def _order_static(model, settings):
    """A scalar candidate can also win a history comparison. Check its full grid."""
    if not settings.get("monotone") or model["kind"] not in ("linear", "torch"):
        return model
    from sklearn.isotonic import IsotonicRegression

    codes = np.arange(model["low"], model["high"] + 0.1, 0.5)
    values = np.array([predict(model, a) for a in codes])
    if not np.isfinite(values).all():
        raise ValueError("ADC 환산 범위에서 유효하지 않은 추정값이 발생했습니다.")
    if np.any(np.diff(values) < 0):
        # Project onto the closest nondecreasing lookup table, never a running
        # maximum in time. Decreasing input can still give decreasing force.
        fit = IsotonicRegression().fit(codes, values)
        model["ordered_curve"] = {"x": fit.X_thresholds_.tolist(), "y": fit.y_thresholds_.tolist()}
    return model


def fit(kind, data, settings):
    from sklearn.isotonic import IsotonicRegression

    if kind in ("torch", "torch_history"):
        model = fit_many([data], settings)[0]
        if model["kind"] != kind:
            raise ValueError("신경망 입력 차원이 모델과 일치하지 않습니다.")
        return _order_static(model, settings)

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
    elif kind == "log":
        return fit_log(data)
    else:
        raise ValueError("지원하지 않는 모델")
    return _order_static(model, settings)


def check_stop(stop):
    if stop and stop():
        raise InterruptedError("학습 중단")


def fit_sets(groups, subsets, settings, progress, stop):
    # Identical trial and person partitions share a fit, never their test points.
    fitted, datasets = {}, {}
    for i, ids in enumerate(subsets, 1):
        check_stop(stop)
        if progress:
            progress("로그·단조·구간 선형 회귀", f"{i} / {len(subsets)}")
        data = list(rows(groups, ids))
        if len({adc for adc, _, _ in data}) < 2:
            raise ValueError("교차검증 학습용 ADC 범위가 부족합니다. 회차를 더 선택하세요.")
        models = {k: fit(k, data, settings) for k in ("isotonic", "linear")}
        failures = {}
        try:
            models["log"] = fit("log", data, settings)
        except ValueError as exc:
            failures["log"] = str(exc)
        fitted[ids] = (models, failures)
        if settings["ml"]:
            datasets[ids, "torch"] = data
            if settings.get("history_length"):
                datasets[ids, "torch_history"] = list(rows(groups, ids, history=True))
    if datasets:
        if progress:
            progress("PyTorch 학습", f"{len(datasets)}개 학습 집합")
        networks = fit_many(list(datasets.values()), settings, stop)
        for (ids, kind), model in zip(datasets, networks, strict=True):
            if kind != model["kind"]:
                raise MLUnavailable("PyTorch 모델과 학습 입력이 일치하지 않습니다.")
            fitted[ids][0][kind] = _order_static(model, settings)
    return fitted


def cross_validate(groups, people, settings, progress, stop):
    folds, missing = plan(groups, people)
    criterion = settings["criterion"]
    if criterion == "lopo" and missing:
        raise ValueError(f"사람별 검증 불가 · {missing}")
    all_ids = tuple(sorted(groups))
    subsets = dict.fromkeys(
        training_ids(groups, test) for scheme in folds.values() for test in scheme.values()
    )
    subsets[all_ids] = None
    fitted = fit_sets(groups, subsets, settings, progress, stop)
    candidates, failures = fitted[all_ids]
    kinds = ["isotonic", "linear", "log"] + (["torch"] if settings["ml"] else [])
    if settings.get("history_length"):
        kinds.append("torch_history")
    reports = {}
    for key, partitions in folds.items():
        check_stop(stop)
        if progress:
            progress("교차검증 결과 집계", key.upper())
        reports[key] = compare(groups, partitions, fitted, kinds)
    if not missing and not reports["lopo"]["best"]:
        missing = "학습 범위와 겹치는 ADC 없음"
    reports["lopo"]["reason"] = missing
    winner = reports[criterion]["best"]
    if not winner:
        raise ValueError("검증할 수 있는 공통 ADC 구간이 없습니다. 다른 회차를 추가하세요.")
    metrics = {
        "criterion": criterion,
        "status": "교차검증",
        "winner": winner,
        "cross_validation": reports,
        "fit_failures": failures,
    }
    # The deployed model is fitted on every accepted run. Its membership is
    # separate from each held-out fold used for the model comparison.
    partition = {"train": list(all_ids), "validation": [], "test": []}
    return candidates, partition, metrics


def holdout(groups, settings, progress, stop):
    """Retain the original independent test option and legacy report shape."""
    partition = split(groups)
    ids = tuple(partition["train"])
    candidates, failures = fit_sets(groups, [ids], settings, progress, stop)[ids]

    def score(kind, role):
        data = list(rows(groups, partition[role], history=kind == "torch_history"))
        return evaluate(candidates[kind], data)

    scores = {k: score(k, "validation") for k in candidates}
    ranked = [k for k in scores if scores[k]["mae"] is not None]
    winner = min(ranked, key=lambda k: scores[k]["mae"]) if ranked else "isotonic"
    final = score(winner, "test")
    return (
        candidates,
        partition,
        {
            "criterion": "holdout",
            "validation": scores,
            "winner": winner,
            "test": final,
            "status": "독립 평가" if ranked and final["evaluated"] else "자료 부족",
            "fit_failures": failures,
        },
    )


def train(
    store,
    selection,
    ml=False,
    *,
    people=None,
    criterion="loto",
    history=False,
    monotone=None,
    progress=None,
    stop=None,
):
    if criterion not in ("loto", "lopo", "holdout"):
        raise ValueError("모델 선택 기준을 확인하세요.")
    if history and not ml:
        raise ValueError("시계열 학습에는 PyTorch 포함을 선택하세요.")
    check_stop(stop)
    history_excluded = {}
    groups, skipped, conditions = collect(
        store, selection, stop, history=history, history_excluded=history_excluded
    )
    people = {rid: (people or {}).get(rid, "").strip() for rid in groups}
    settings = {
        "window_ms": WINDOW_MS,
        "feature": "median",
        "history_length": HISTORY_COUNT if history else 0,
        "monotone": history if monotone is None else monotone,
        "weight": "equal_run",
        "criterion": criterion,
        "ml": {"epochs": 400, "lr": 0.02, "seed": 17} if ml else None,
    }
    if criterion == "holdout":
        candidates, partition, metrics = holdout(groups, settings, progress, stop)
    else:
        candidates, partition, metrics = cross_validate(groups, people, settings, progress, stop)
    check_stop(stop)
    chosen = candidates[metrics["winner"]]
    metrics["assumed_zero_lag"] = [rid for rid, g in groups.items() if g["sync"]["lag_ms"] is None]
    metrics["runs"] = len(groups)
    metrics["skipped"] = skipped
    metrics["history_excluded"] = sum(history_excluded.values())
    training_id, model_id = uuid4().hex, uuid4().hex
    manifest = {
        "training_id": training_id,
        "model_id": model_id,
        "created": now(),
        "selection": selection,
        "groups": groups,
        "history_excluded": history_excluded,
        "people": people,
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
            # A sequence model has no one-dimensional ADC lookup table.
            static = {k: v for k, v in candidates.items() if k != "torch_history"}
            writer.writerow(["adc", *static])
            for adc in np.arange(chosen["low"], chosen["high"] + 0.1, 0.5):
                writer.writerow([adc, *[predict(v, adc) for v in static.values()]])
            sync_file(handle)
        check_stop(stop)
        published = manifest_dir.rename(store.training / training_id)
        try:
            model_dir.rename(store.models / model_id)
        except OSError:
            published.rename(manifest_dir)
            raise
    return model_id
