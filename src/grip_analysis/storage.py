"""Local analysis snapshots. Edits create new versions and deletion is explicit."""

import csv
import json
import os
import re
import shutil
import stat
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from uuid import uuid4

from .alignment import match
from .domain import Analysis, Conditions, Edit, Pair, Preview, Reading, Run, Sample, Sync


def child(folder, name):
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("잘못된 저장 ID")
    return folder / name


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sync_file(handle):
    handle.flush()
    os.fsync(handle.fileno())


def write_json(path, data):
    tmp = path.with_name(f".{uuid4().hex}.tmp")
    with tmp.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        sync_file(handle)
    tmp.replace(path)


def write_csv(path, row_class, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, [f.name for f in fields(row_class)])
        writer.writeheader()
        writer.writerows(asdict(r) for r in rows)
        sync_file(handle)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _entries(path):
    """Walk without following links, including broken links and hidden entries."""
    info = path.lstat()
    yield path, info
    if stat.S_ISDIR(info.st_mode):
        for item in sorted(path.iterdir()):
            yield from _entries(item)


def path_size(path):
    """Logical file bytes. Filesystem allocation and metadata may differ."""
    return sum(info.st_size for _, info in _entries(Path(path)) if stat.S_ISREG(info.st_mode))


def _last_revision(folder):
    marker = folder / ".last-revision.json"
    if marker.is_symlink():
        raise ValueError("분석 버전 번호 파일을 확인하세요.")
    if not marker.exists():
        return 0
    value = read_json(marker)
    if type(value) is not int or value < 0:
        raise ValueError("분석 버전 번호 파일을 확인하세요.")
    return value


@dataclass(frozen=True)
class DeletionPlan:
    run_id: str
    revisions: tuple[str, ...] | None
    size_bytes: int
    clip_count: int
    _targets: tuple[Path, ...] = field(repr=False)
    _snapshot: tuple = field(repr=False)
    _video: str | None = field(repr=False)
    _last: int = field(repr=False)


class CleanupError(OSError):
    """The removal has committed but the staging folder could not be purged."""


class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.runs = self.root / "runs"
        self.models = self.root / "calibrations"
        self.training = self.root / "training"
        for d in (self.runs, self.models, self.training):
            d.mkdir(exist_ok=True, parents=True)

    def check_writable(self):
        from tempfile import TemporaryFile

        with TemporaryFile(dir=self.runs) as probe:
            probe.write(b"ok")
            sync_file(probe)

    def folder(self, run_id):
        return child(self.runs, run_id)

    def create(self, run):
        path = self.folder(run.run_id)
        path.mkdir()
        (path / "raw").mkdir()
        (path / "analysis").mkdir()
        self.update(run)
        return path / "raw"

    def update(self, run):
        write_json(self.folder(run.run_id) / "run.json", asdict(run))

    def run(self, run_id):
        data = read_json(self.folder(run_id) / "run.json")
        if data["run_id"] != run_id:
            raise ValueError("회차 ID 불일치")
        if data["conditions"]:
            data["conditions"] = Conditions(**data["conditions"])
        return Run(**data)

    def list_runs(self):
        return sorted(
            (self.run(p.parent.name) for p in self.runs.glob("*/run.json")),
            key=lambda run: run.created,
            reverse=True,
        )

    def samples(self, run_id):
        raw = self.folder(run_id) / "raw"
        path = raw / "adc.csv"
        if not path.exists():
            path = raw / "adc.csv.partial"
        if not path.exists():
            return []
        result = []
        for row in read_csv(path):
            try:
                result.append(Sample(**{k: int(v) for k, v in row.items()}))
            except (TypeError, ValueError):
                if not path.name.endswith("partial"):
                    raise
                break
        return result

    def revisions(self, run_id):
        folder = self.folder(run_id) / "analysis"
        names = (
            p.name
            for p in folder.glob("r[0-9]*")
            if re.fullmatch(r"r[0-9]{6,}", p.name) and p.is_dir()
        )
        return sorted(names, key=lambda name: int(name[1:]))

    def deletion_plan(self, run_id, revisions=None):
        """None selects one whole run. An empty version selection never selects a run."""
        folder = self.folder(run_id)
        if self.root.is_symlink() or self.runs.is_symlink():
            raise ValueError("회차 폴더가 심볼릭 링크입니다.")
        sizes, snapshot = {}, []
        for path, info in _entries(folder):
            if stat.S_ISREG(info.st_mode):
                sizes[path] = info.st_size
            elif not stat.S_ISDIR(info.st_mode):
                raise ValueError("링크 또는 특수 파일이 있는 회차는 삭제할 수 없습니다.")
            snapshot.append(
                (path, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            )
        run = self.run(run_id)
        versions = self.revisions(run_id)
        analysis, media = folder / "analysis", folder / "media"
        video = run.video
        last = 0
        if revisions is None:
            targets = (folder,)
            selected = None
            clips = [p for p in sizes if p.parent == media and p.suffix == ".mp4"]
            removed = sizes
        else:
            names = (revisions,) if isinstance(revisions, str) else tuple(revisions)
            if not names or not all(isinstance(name, str) for name in names):
                raise ValueError("삭제할 분석 버전을 다시 선택하세요.")
            chosen = set(names)
            if not chosen.issubset(versions):
                raise ValueError("삭제할 분석 버전을 다시 선택하세요.")
            selected = tuple(name for name in versions if name in chosen)
            remaining = [name for name in versions if name not in chosen]
            syncs = {name: read_json(analysis / name / "sync.json") for name in versions}
            if not all(isinstance(sync, dict) for sync in syncs.values()):
                raise ValueError("분석 버전의 영상 정보를 확인하세요.")

            def referenced(names):
                return {
                    child(media, key).with_suffix(".mp4")
                    for name in names
                    if (key := syncs[name].get("clip"))
                }

            # The same trimmed video can be referenced by many independent snapshots.
            clips = (referenced(selected) - referenced(remaining)) & sizes.keys()
            targets = (*(analysis / name for name in selected), *sorted(clips))
            # Look up each file's owning revision once, even for large batch removals.
            removed = {}
            for p, n in sizes.items():
                parts = p.relative_to(folder).parts
                if p in clips or (
                    len(parts) >= 3 and parts[0] == "analysis" and parts[1] in chosen
                ):
                    removed[p] = n
            if versions[-1] in selected:
                if remaining:
                    video = syncs[remaining[-1]].get("video")
                elif run.status != "video_only":
                    video = None
                last = max(_last_revision(folder), int(versions[-1][1:]))

        # A user may have opened a file inside the store itself as an original.
        movies = {p.resolve() for p in removed if p.suffix.lower() in (".mov", ".mp4")}
        if movies:
            self._check_sources(movies)
        return DeletionPlan(
            run_id,
            selected,
            sum(removed.values()),
            len(clips),
            targets,
            tuple(snapshot),
            video,
            last,
        )

    def _check_sources(self, movies):
        for folder in self.runs.iterdir():
            if folder.is_symlink() or not folder.is_dir():
                continue
            paths = [folder / "run.json"]
            if not (folder / "analysis").is_symlink():
                paths.extend(
                    p / "sync.json"
                    for p in (folder / "analysis").glob("r[0-9]*")
                    if not p.is_symlink()
                )
            for path in paths:
                if not path.is_symlink() and path.is_file():
                    data = read_json(path)
                    if not isinstance(data, dict) or not isinstance(data.get("video"), str | None):
                        raise ValueError("원본 영상 정보를 확인할 수 없습니다.")
                    source = data.get("video")
                    if source and Path(source).resolve() in movies:
                        raise ValueError(
                            "삭제 대상에 원본 영상이 있습니다. 원본을 먼저 다른 위치에 보관하세요."
                        )

    def delete(self, plan):
        """Recheck the confirmation, then stage all selected entries before purging."""
        current = self.deletion_plan(plan.run_id, plan.revisions)
        if current != plan:
            raise ValueError("확인 후 회차 내용이 변경되었습니다. 삭제 대상을 다시 확인하세요.")
        folder = self.folder(current.run_id)
        stage = self.root / f".deleting-{uuid4().hex}"
        stage.mkdir(mode=0o700)
        moved = []
        try:
            replacements = []
            if current._last:
                run = self.run(current.run_id)
                if current._video != run.video:
                    run.video = current._video
                    replacements.append((folder / "run.json", asdict(run)))
                # Even after deleting every snapshot, its old ID may appear in a
                # training manifest. Never assign that ID to another snapshot.
                replacements.append((folder / ".last-revision.json", current._last))
            for path, data in replacements:
                write_json(stage / (path.name + ".new"), data)

            def move_out(path):
                backup = stage / path.name
                path.rename(backup)
                moved.append((path, backup))

            for path in current._targets:
                move_out(path)
            for path, _ in replacements:
                if path.exists():
                    move_out(path)
                (stage / (path.name + ".new")).replace(path)
        except Exception:
            # Try every rollback, even if one original cannot be put back.
            failure = None
            for original, backup in reversed(moved):
                try:
                    backup.replace(original)
                except OSError as exc:
                    failure = exc
            if failure:
                raise OSError(f"복원하지 못한 원본 파일이 남아 있습니다. {stage}") from failure
            shutil.rmtree(stage)
            raise
        try:
            shutil.rmtree(stage)
        except OSError as exc:
            raise CleanupError(
                f"목록에서 제거했지만 임시 폴더 정리에 실패했습니다. {stage}"
            ) from exc

    def load_previews(self, run_id, revision):
        path = child(self.folder(run_id) / "analysis", revision) / "preview.csv"
        return [
            Preview(
                row["reading_id"],
                float(row["adc"]) if row["adc"] else None,
                float(row["kg"]) if row["kg"] else None,
                row["source"],
                row["model_id"] or None,
            )
            for row in read_csv(path)
        ]

    def save(self, run_id, analysis):
        from .preview import previews

        run = self.run(run_id)
        if run.readonly:
            raise ValueError("불완전 회차는 열람만 가능합니다.")
        pairs = match(run, self.samples(run_id), analysis)
        preview = previews(self, run, pairs)
        folder = self.folder(run_id) / "analysis"
        previous = self.revisions(run_id)
        last = max(_last_revision(folder.parent), int(previous[-1][1:]) if previous else 0)
        revision = f"r{last + 1:06d}"
        tmp = folder / f".{uuid4().hex}"
        tmp.mkdir()
        write_json(tmp / "sync.json", asdict(analysis.sync))
        if analysis.photo_frames:
            write_json(tmp / "photo_frames.json", analysis.photo_frames)
        write_csv(tmp / "readings.csv", Reading, analysis.readings)
        if analysis.frames:
            with (tmp / "frames.jsonl").open("x", encoding="utf-8") as frames:
                for frame in analysis.frames:
                    frames.write(json.dumps(frame, allow_nan=False) + "\n")
                sync_file(frames)
        with (tmp / "edits.jsonl").open("x", encoding="utf-8") as edits:
            for edit in analysis.edits:
                edits.write(json.dumps(asdict(edit), ensure_ascii=False, allow_nan=False) + "\n")
            sync_file(edits)
        write_csv(tmp / "pairs.csv", Pair, pairs)
        write_csv(tmp / "preview.csv", Preview, preview)
        tmp.rename(folder / revision)
        if analysis.sync.video and analysis.sync.video != run.video:
            run.video = analysis.sync.video
            self.update(run)
        return revision

    def load(self, run_id, revision=None):
        if not revision:
            versions = self.revisions(run_id)
            if not versions:
                return Analysis(Sync(video=self.run(run_id).video))
            revision = versions[-1]
        folder = child(self.folder(run_id) / "analysis", revision)
        sync = Sync(**read_json(folder / "sync.json"))
        readings = [
            Reading(
                int(r["frame"]),
                float(r["t_read"]),
                float(r["kg"]) if r["kg"] else None,
                r["evidence"],
                r["warning"],
                r["source"],
                r.get("text", ""),
            )
            for r in read_csv(folder / "readings.csv")
        ]
        edits = (folder / "edits.jsonl").read_text(encoding="utf-8").splitlines()
        frames = folder / "frames.jsonl"
        evidence = []
        if frames.exists():
            with frames.open(encoding="utf-8") as handle:
                evidence = [json.loads(line) for line in handle]
        analysis = Analysis(sync, readings, [Edit(**json.loads(line)) for line in edits], evidence)
        photos = folder / "photo_frames.json"
        if photos.exists():
            selections = read_json(photos)
            if not isinstance(selections, dict):
                raise ValueError("대표 사진 정보의 형식이 올바르지 않습니다.")
            for key, frame in selections.items():
                analysis.set_photo(key, frame)
        return analysis

    def active(self):
        path = self.root / "active.json"
        return read_json(path) if path.exists() else {"model_id": None, "previous": None}

    def activate(self, model_id):
        if model_id:
            self.model(model_id)
        current = self.active()["model_id"]
        if current != model_id:
            write_json(self.root / "active.json", {"model_id": model_id, "previous": current})

    def rollback(self):
        self.activate(self.active()["previous"])

    def model(self, model_id):
        return read_json(child(self.models, model_id) / "model.json")

    def pinned(self, conditions):
        model_id = self.active()["model_id"]
        if model_id and self.model(model_id)["conditions"] == asdict(conditions):
            return model_id
        return None
