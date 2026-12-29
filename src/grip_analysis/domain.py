"""Immutable acquisition data and editable, versioned analysis."""

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from math import isfinite
from uuid import uuid4

from .protocol import DURATION_S, PROTOCOL_VERSION, SAMPLE_COUNT

RUN_NAME_LIMIT = 60


def now():
    return datetime.now(UTC).isoformat()


def normalize_run_name(text: str) -> str:
    """Names are optional display metadata, independent of IDs and measurement conditions."""
    if not isinstance(text, str):
        raise TypeError("회차 이름은 문자열로 입력하세요.")
    name = " ".join(text.split())
    if len(name) > RUN_NAME_LIMIT:
        raise ValueError(f"회차 이름은 {RUN_NAME_LIMIT}자까지 입력할 수 있습니다.")
    return name


@dataclass(frozen=True)
class Conditions:
    sensor: str
    resistance: str
    voltage: str
    mount: str

    def __post_init__(self):
        if not all(s.strip() for s in asdict(self).values()):
            raise ValueError("센서, 저항, 전원, 장착 조건을 모두 입력하세요.")


@dataclass(frozen=True)
class Sample:
    index: int
    elapsed_us: int
    adc: int


@dataclass
class Run:
    conditions: Conditions | None
    run_id: str = field(default_factory=lambda: str(uuid4()))
    created: str = field(default_factory=now)
    synthetic: bool = False
    protocol: int = PROTOCOL_VERSION
    status: str = "incomplete"
    complete: bool = False
    transfer_id: str | None = None
    port: str | None = None
    count: int = 0
    led_us: int | None = None
    max_late_us: int | None = None
    crc: int | None = None
    reason: str = "수신 미완료"
    model_id: str | None = None
    video: str | None = None
    acquisition: dict | None = None
    name: str = ""

    def __post_init__(self):
        self.name = normalize_run_name(self.name)

    @property
    def duration_s(self):
        if self.acquisition:
            return self.acquisition["duration_us"] / 1e6
        # Previously saved measurements only recorded the actual LED duration.
        return round((self.led_us or 0) / 1e6) or DURATION_S

    @property
    def training_candidate(self):
        return (
            self.complete
            and self.status == "complete"
            and not self.synthetic
            and self.conditions is not None
            and self.protocol == PROTOCOL_VERSION
            and self.count == SAMPLE_COUNT
        )

    @property
    def readonly(self):
        return self.status == "incomplete" or (not self.complete and self.status != "video_only")


@dataclass(frozen=True)
class Reading:
    frame: int
    t_read: float
    kg: float | None
    evidence: str = ""
    warning: str = ""
    source: str = "lcd"
    text: str = ""

    @property
    def reading_id(self):
        return f"F{self.frame:03d}"


@dataclass(frozen=True)
class Edit:
    reading_id: str
    action: str
    kg: float | None = None
    at: str = field(default_factory=now)

    def __post_init__(self):
        if self.action not in (
            "approve",
            "auto_approve",
            "unapprove",
            "correct",
            "exclude",
            "restore",
            "invalidate",
        ):
            raise ValueError("지원하지 않는 수정")
        if self.action == "correct" and (self.kg is None or not isfinite(self.kg) or self.kg < 0):
            raise ValueError("수정할 kg를 확인하세요.")


@dataclass
class Sync:
    t_on: float | None = None
    t_off: float | None = None
    lag_ms: float | None = None
    confirmed: bool = False
    video: str | None = None
    rotation: int = 0
    lcd: list = field(default_factory=list)
    led: list = field(default_factory=list)
    digits: int = 4
    reference: int = 0
    period: float | None = None
    phase: float | None = None
    backlight_mode: str = "auto"
    roi_mode: str = "auto"
    # The original path remains available for changing the interval. The local
    # review clip is shared across revisions of the same measurement window.
    clip: str | None = None
    led_source: str = ""

    def __post_init__(self):
        if self.lcd and self.roi_mode == "auto":
            # Old revisions stored corners only for an explicit manual selection.
            self.roi_mode = "manual"
        if self.roi_mode not in {"auto", "manual", "fixed"}:
            raise ValueError("LCD 위치 처리 모드를 확인하세요.")
        if self.backlight_mode not in {"auto", "on", "off"}:
            raise ValueError("백라이트 처리 모드를 확인하세요.")

    def aligned(self, run):
        return bool(
            run.led_us
            and self.t_on is not None
            and self.t_off is not None
            and 0 <= self.t_on < self.t_off
            and isfinite(self.t_off)
            and (self.lag_ms is None or isfinite(self.lag_ms))
        )


@dataclass
class Analysis:
    sync: Sync = field(default_factory=Sync)
    readings: list[Reading] = field(default_factory=list)
    edits: list[Edit] = field(default_factory=list)
    frames: list[dict] = field(default_factory=list)
    # Presentation only. The original Reading and its evidence determine ADC matching.
    photo_frames: dict[str, int] = field(default_factory=dict)

    def set_photo(self, reading_id: str, frame: int) -> bool:
        """Choose a neighbouring absolute frame, or reset by choosing the reading itself."""
        original = next((r.frame for r in self.readings if r.reading_id == reading_id), None)
        if original is None:
            raise ValueError("판독 ID 오류")
        if type(frame) is not int or frame < 0 or abs(frame - original) > 2:
            raise ValueError("판독 시점에서 앞뒤 두 프레임까지만 선택할 수 있습니다.")
        if frame == original:
            return self.photo_frames.pop(reading_id, None) is not None
        if self.frames and record_for(self.frames, frame) is None:
            raise ValueError("저장한 영상 구간에 없는 프레임입니다.")
        if self.photo_frames.get(reading_id) == frame:
            return False
        self.photo_frames[reading_id] = frame
        return True

    def change(self, reading_id, action, kg=None):
        if not any(r.reading_id == reading_id for r in self.readings):
            raise ValueError("판독 ID 오류")
        self.edits.append(Edit(reading_id, action, kg))
        self.sync.confirmed = False


def record_for(frames, index):
    """Look up an original frame number in a contiguous, possibly trimmed record."""
    if frames:
        pos = index - frames[0].get("frame", 0)
        if 0 <= pos < len(frames) and frames[pos].get("frame") == index:
            return frames[pos]
    return None


@dataclass(frozen=True)
class Pair:
    run_id: str
    reading_id: str
    frame: int
    t_read: float
    lag_ms: float | None
    t_led_ms: float | None
    t_adc_ms: float | None
    count: int
    adc: float | None
    window: str
    mad: float | None
    display_kg: float | None
    corrected_kg: float | None
    approved_kg: float | None
    approved: bool
    peak: bool
    source: str
    reason: str


@dataclass(frozen=True)
class Preview:
    reading_id: str
    adc: float | None
    kg: float | None
    source: str
    model_id: str | None = None
