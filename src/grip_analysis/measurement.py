"""Import a measured movie without copying the source or changing its clock."""

from dataclasses import replace
from fractions import Fraction
from hashlib import blake2b
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .auto_review import auto_review
from .domain import Analysis
from .storage import child
from .video import Movie, analyze, measure_roi, reanalyze


def clip_path(folder, key):
    return child(folder / "media", key).with_suffix(".mp4")


def open_recording(folder, analysis, cancelled):
    """Prefer original pixels. A trimmed review copy also works offline."""
    cfg, rows = analysis.sync, analysis.frames
    try:
        movie = Movie.open(cfg.video, cancelled)
        if rows and any(
            not 0 <= row["frame"] < len(movie.pts)
            or movie.pts[row["frame"]] != row["pts"]
            or abs(movie.times[row["frame"]] - row["seconds"]) > 1e-6
            for row in rows
        ):
            raise ValueError("기록과 영상 시각이 다릅니다. 원본 연결을 확인하세요.")
        return movie
    except InterruptedError:
        raise
    except (OSError, ValueError):
        if not cfg.clip or not rows:
            raise
    clip = Movie.open(clip_path(folder, cfg.clip), cancelled)
    times = [row["seconds"] for row in rows]
    if len(times) != len(clip.times) or not np.allclose(
        np.subtract(times, times[0]), clip.times, atol=2e-6, rtol=0
    ):
        raise ValueError("보관한 영상과 프레임 시각이 다릅니다. 원본을 확인하세요.")
    return Movie(cfg.video, [r["pts"] for r in rows], times, rows[0]["frame"], clip)


def _write_clip(path, movie, rows, emit, stop):
    """Silent, upright review MP4. Keep irregular frame spacing and fast seeking."""
    import av

    base = Fraction(1, 1_000_000)
    start = rows[0]["frame"]
    times = [r["seconds"] for r in rows]
    rate = Fraction(len(times) - 1) / Fraction(times[-1] - times[0])
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=rate.limit_denominator(1001))
        encoder = stream.codec_context
        encoder.options = {"crf": "17", "preset": "veryfast", "bf": "0"}
        stream.time_base = stream.codec_context.time_base = base
        stream.codec_context.gop_size = 24
        stream.codec_context.thread_count = 4
        for i, image in movie.frames(0, start, start + len(rows)):
            if stop():
                raise InterruptedError("영상 구간 저장 중단")
            if i == start:
                encoder.height, encoder.width = image.shape[:2]
                encoder.pix_fmt = (
                    "yuv420p" if not (encoder.height % 2 or encoder.width % 2) else "yuv444p"
                )
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts = round((times[i - start] - times[0]) / base)
            frame.time_base = base
            output.mux(stream.encode(frame))
            if (i - start) % 30 == 0:
                emit("측정 영상 저장", f"{i - start + 1} / {len(rows)}")
        output.mux(stream.encode())
    # Check packet timestamps without decoding another copy of the video.
    with av.open(str(path)) as saved:
        pts = [float(p.pts * p.time_base) for p in saved.demux(video=0) if p.pts is not None]
    if len(pts) != len(times) or not np.allclose(
        np.subtract(times, times[0]), pts, atol=2e-6, rtol=0
    ):
        raise ValueError("영상 구간 저장 후 프레임 시각 검증에 실패했습니다.")


def save_clip(folder, movie, data, emit, stop):
    """Write a single shared copy per source/window, atomically, across all edits."""
    if movie.review:
        return
    rows = data.frames
    stat = Path(movie.path).stat()
    identity = (movie.path, stat.st_size, stat.st_mtime_ns, rows[0]["frame"], rows[-1]["frame"])
    key = blake2b(repr(identity).encode(), digest_size=16).hexdigest()
    path = clip_path(folder, key)
    if not path.is_file():
        path.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            out = Path(tmp) / "interval.mp4"
            _write_clip(out, movie, rows, emit, stop)
            if stop():
                raise InterruptedError("영상 구간 저장 중단")
            out.replace(path)
    data.sync.clip = key


def prepare_measurement(movie, cfg, run, samples, emit, stop, *, previous=None):
    """Find both edges before doing any OCR. Unresolved imports stay in alignment."""
    from .red_led import detect_red_led

    cfg = replace(cfg, video=movie.path, confirmed=False)
    if (cfg.t_on is None or cfg.t_off is None) and cfg.led:
        emit("LED 영역 확인", "점등·소등 찾는 중")
        measure_roi(movie, cfg, run.led_us, stop)
        cfg.led_source = "roi"
    elif cfg.t_on is None and cfg.t_off is None and not movie.review:
        emit("빨간 LED 탐색", "디스플레이 왼쪽 위 우선")
        found = detect_red_led(
            movie, run.led_us, cfg.rotation, lambda i, n: emit("빨간 LED 탐색", f"{i} / {n}"), stop
        )
        if found:
            cfg.led, cfg.t_on, cfg.t_off = found
            cfg.led_source = "red"
    if stop():
        raise InterruptedError("영상 분석 중단")
    if not cfg.aligned(run):
        if previous is not None:
            raise ValueError("LED 점등·소등을 찾지 못했습니다. 두 시각을 직접 지정하세요.")
        return Analysis(cfg)
    if abs(cfg.t_off - cfg.t_on - run.led_us / 1e6) > 0.25:
        raise ValueError(
            "LED 점등 길이가 보드 기록과 0.25초 넘게 다릅니다. 점등·소등을 확인하세요."
        )
    if previous is None:
        data = analyze(movie, cfg, emit, stop, led_us=run.led_us)
    else:
        data = reanalyze(movie, cfg, previous, emit, stop, led_us=run.led_us)
    if stop():
        raise InterruptedError("영상 분석 중단")
    auto_review(run, samples, data)
    return data


def import_measurement(store, run, movie, cfg, emit, stop, *, previous=None):
    data = prepare_measurement(
        movie, cfg, run, store.samples(run.run_id), emit, stop, previous=previous
    )
    if data.frames:
        save_clip(store.folder(run.run_id), movie, data, emit, stop)
    if stop():
        raise InterruptedError("영상 분석 중단")
    return store.save(run.run_id, data)
