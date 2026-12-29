"""Protocol 3. One start command per explicit request, no retries or resampling."""

import re
import secrets
import time
from binascii import crc_hqx
from contextlib import ExitStack
from dataclasses import dataclass
from threading import Lock

from . import protocol as spec
from .domain import Run, Sample
from .storage import sync_file

# None is a deliberate snapshot when no model matched the measurement conditions.
_AUTO_MODEL = object()


@dataclass(frozen=True)
class Limits:
    boot: float = 2.0
    warning: float = 1.0
    header: float = 3.0
    total: float = spec.DURATION_S + 5.0  # Includes the end tone and serial delivery.
    flush: float = 0.5


class InvalidStream(ValueError):
    pass


def numbers(fields, size):
    if len(fields) != size or not all(f.isdigit() and len(f) <= 10 for f in fields):
        raise InvalidStream("숫자 또는 필드 형식 오류")
    return list(map(int, fields))


class Decoder:
    def __init__(self, txid):
        if not re.fullmatch("[0-9A-F]{8}", txid):
            raise ValueError("잘못된 전송 ID")
        self.txid = txid.encode("ascii")
        self.expected_begin = (
            f"BEGIN,{spec.PROTOCOL_VERSION},{txid},{spec.SAMPLE_COUNT},{spec.INTERVAL_US}\n"
        ).encode("ascii")
        self.header = False
        self.samples = []
        self.crc = 0xFFFF
        self.max_late = 0
        self.led_us = None
        self.buffer = bytearray()
        self.error = ""
        self.done = False

    @property
    def needs_review(self):
        return (
            self.led_us is None
            or self.max_late > spec.TIMING_TOLERANCE_US
            or abs(self.led_us - spec.DURATION_US) > spec.TIMING_TOLERANCE_US
        )

    def feed(self, data, on_sample):
        self.buffer.extend(data)
        while (end := self.buffer.find(b"\n")) >= 0:
            raw = bytes(self.buffer[: end + 1])
            del self.buffer[: end + 1]
            if self.done:
                self.error = self.error or "END 뒤 추가 입력"
            elif not self.error:
                try:
                    self._parse(raw, on_sample)
                except InvalidStream as exc:
                    self.error = str(exc)
            # Drain damaged streams through END to preserve the full evidence.
            if raw.startswith((b"END,", b"ERR,", b"READY,")):
                self.done = True
        if self.done and self.buffer:
            self.error = self.error or "END 뒤 미완성 입력"
        if len(self.buffer) > 256:
            self.error = self.error or "LF 누락"
            self.buffer.clear()

    def _parse(self, raw, on_sample):
        tag, *fields = raw[:-1].split(b",")
        if tag == b"READY":
            raise InvalidStream("측정 중 보드 재시작")
        if tag == b"ERR":
            raise InvalidStream("장치 오류 " + raw.decode("ascii", "replace").strip())
        if not self.header:
            if raw != self.expected_begin:
                raise InvalidStream(
                    f"BEGIN 규격·ID·주기 오류 · {spec.SAMPLE_COUNT}개 / {spec.INTERVAL_US} µs 필요"
                )
            self.header = True
        elif tag == b"D":
            i, us, adc = numbers(fields, 3)
            late = us - i * spec.INTERVAL_US
            if i != len(self.samples) or i >= spec.SAMPLE_COUNT:
                raise InvalidStream(f"순번 누락·중복·순서 오류 ({i})")
            if (
                adc > spec.ADC_MAX
                or not 0 <= late < spec.INTERVAL_US
                or (i and us <= self.samples[-1].elapsed_us)
            ):
                raise InvalidStream(f"ADC 또는 보드 시각 오류 ({i})")
            sample = Sample(i, us, adc)
            on_sample(sample)
            self.samples.append(sample)
            self.max_late = max(self.max_late, late)
        elif tag == b"END":
            if not fields or fields[0] != self.txid:
                raise InvalidStream("END 전송 ID 불일치")
            count, led, maximum, crc = numbers(fields[1:], 4)
            if count != spec.SAMPLE_COUNT or count != len(self.samples):
                raise InvalidStream("표본 수 불일치")
            if self.samples[-1].elapsed_us >= led or maximum != self.max_late:
                raise InvalidStream("점등 시간 또는 최대 지연 불일치")
            if crc != self.crc:
                raise InvalidStream("CRC 불일치")
            self.led_us = led
            return
        else:
            raise InvalidStream("예상하지 않은 행 또는 보드 재시작")
        self.crc = crc_hqx(raw, self.crc)


def send(port, data):
    if port.write(data) != len(data):
        raise OSError("명령 전송 중단")


def connect(device, limits=Limits()):
    import serial

    port = serial.Serial(
        device,
        baudrate=spec.BAUD_RATE,
        bytesize=8,
        parity="N",
        stopbits=1,
        timeout=0.05,
        write_timeout=1,
    )
    try:
        return Receiver.ready(port, limits)
    except Exception:
        port.close()
        raise


class Receiver:
    def __init__(self, port, last_id, limits=Limits()):
        self.port, self.last_id, self.limits = port, last_id, limits
        self.lock = Lock()
        self.usable = True

    @classmethod
    def ready(cls, port, limits=Limits()):
        time.sleep(limits.boot)
        port.reset_input_buffer()
        send(port, b"?\n")
        deadline = time.monotonic() + limits.header
        buf = bytearray()
        while time.monotonic() < deadline and len(buf) < 64:
            buf.extend(port.read(1))
            if buf.endswith(b"\n"):
                m = re.fullmatch(
                    rb"READY," + str(spec.PROTOCOL_VERSION).encode() + rb",(NONE|[A-F0-9]{8})\n",
                    buf,
                )
                if m:
                    return cls(port, m[1].decode(), limits)
                raise InvalidStream(f"준비 응답 오류 {bytes(buf)!r}")
        raise TimeoutError("준비 응답 시간 초과")

    def check_port(self):
        if not self.usable or not getattr(self.port, "is_open", True):
            raise OSError("포트 연결이 끊어졌습니다.")
        # Query the driver without consuming pending bytes or sending commands.
        _ = self.port.in_waiting

    def close(self):
        self.usable = False
        self.port.close()

    def acquire(
        self,
        store,
        conditions,
        progress=lambda *_: None,
        cancelled=lambda: False,
        *,
        synthetic=False,
        model_id=_AUTO_MODEL,
        name="",
    ):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("이미 측정 중입니다.")
        try:
            if not self.usable:
                raise RuntimeError("포트를 다시 연결하세요.")
            txid = secrets.token_hex(4).upper()
            while txid == self.last_id:
                txid = secrets.token_hex(4).upper()
            if synthetic:
                model_id = None
            elif model_id is _AUTO_MODEL:
                model_id = store.pinned(conditions)
            run = Run(
                conditions,
                name=name,
                transfer_id=txid,
                port=self.port.name,
                synthetic=synthetic,
                model_id=model_id,
                acquisition=spec.acquisition_profile(),
            )
            raw = store.create(run)
            decoder = Decoder(txid)
            try:
                with ExitStack() as stack:
                    binary = stack.enter_context(
                        (raw / "serial.bin.partial").open("xb", buffering=0)
                    )
                    table = stack.enter_context((raw / "adc.csv.partial").open("xb", buffering=0))
                    columns = b"index,elapsed_us,adc\n"
                    if table.write(columns) != len(columns):
                        raise OSError("ADC 헤더 쓰기 실패")
                    sync_file(table)
                    sync_file(binary)
                    self.last_id = txid
                    try:
                        if cancelled():
                            raise InterruptedError("사용자 중단")
                        self.check_port()
                        start = time.monotonic()
                        send(self.port, f"S,{txid}\n".encode())
                        progress([], "시작 응답 대기")
                        self._receive(decoder, binary, table, progress, cancelled, start)
                    finally:
                        try:
                            sync_file(binary)
                        finally:
                            sync_file(table)
                run.count = len(decoder.samples)
                run.led_us = decoder.led_us
                run.max_late_us = decoder.max_late
                run.crc = decoder.crc
                review = decoder.needs_review
                run.status = "review" if review else "complete"
                run.reason = "보드 지연 검토 필요" if review else ""
                for filename in ("serial.bin", "adc.csv"):
                    (raw / (filename + ".partial")).rename(raw / filename)
                run.complete = True
                store.update(run)
            except Exception as exc:  # noqa: BLE001 - persist every failure before leaving the acquisition
                self.usable = False
                run.status, run.complete = "incomplete", False
                run.count = len(decoder.samples)
                run.reason = " / ".join(
                    dict.fromkeys(filter(None, [decoder.error, str(exc) or type(exc).__name__]))
                )
                for filename in ("serial.bin", "adc.csv"):
                    if (raw / filename).exists():
                        (raw / filename).rename(raw / (filename + ".partial"))
                store.update(run)
            return run
        finally:
            self.lock.release()

    def _receive(self, decoder, binary, table, progress, cancelled, start):
        def record(s):
            row = f"{s.index},{s.elapsed_us},{s.adc}\n".encode()
            if table.write(row) != len(row):
                raise OSError("ADC 표본 쓰기 실패")

        last = flush = tick = start
        while not decoder.done:
            if cancelled():
                raise InterruptedError("사용자 중단")
            block = self.port.read(max(1, min(self.port.in_waiting, 65536)))
            current = time.monotonic()
            if block:
                if binary.write(block) != len(block):
                    raise OSError("원문 쓰기 실패")
                last = current
            if current - start > self.limits.total:
                raise TimeoutError("전체 시간 초과 · END 미완성")
            if not decoder.header and current - start > self.limits.header:
                raise TimeoutError("BEGIN 대기 시간 초과")
            had_header = decoder.header
            count_before = len(decoder.samples)
            if block:
                decoder.feed(block, record)
            if current - flush >= self.limits.flush:
                binary.flush()
                table.flush()
                flush = current
            full = len(decoder.samples) == spec.SAMPLE_COUNT
            last_sample = full and count_before < spec.SAMPLE_COUNT
            if current - tick >= 0.1 or last_sample or decoder.done or had_header != decoder.header:
                state = "측정 중" if decoder.header else "시작 응답 대기"
                if full:
                    # END follows the buzzer, outside the sampled LED window.
                    state = "저장 중" if decoder.done else "종료음 · END 확인 대기"
                if current - last >= self.limits.warning:
                    state = "입력 대기 · END 확인 대기" if full else "입력 대기"
                progress(list(decoder.samples), decoder.error or state)
                tick = current
        if decoder.error or decoder.led_us is None:
            raise InvalidStream(decoder.error or "END 미완성")
