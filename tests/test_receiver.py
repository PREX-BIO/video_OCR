from binascii import crc_hqx
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest

from grip_analysis import receiver
from grip_analysis.domain import Analysis
from grip_analysis.receiver import InvalidStream, Limits, Receiver

# Independent CCITT-FALSE reference, calculated bit by bit with polynomial 0x1021.
HEADER = b"BEGIN,3,13A9BD04,500,20000\n"
BODY = b"".join(f"D,{i},{i * 20000 + 12},{i}\n".encode() for i in range(500))
END = b"END,13A9BD04,500,10000000,12,54644\n"
STREAM = HEADER + BODY + END


class Port:
    name = "mock"

    def __init__(self, stream=STREAM, ready=b"READY,3,12345678\n", fragment=True):
        self.stream = stream
        self.ready = ready
        self.rng = Random(42)
        self.buffer = b""
        self.sent = []
        self.fragment = fragment
        self.empty_reads = 0
        self.closed = False

    @property
    def in_waiting(self):
        return self.rng.randrange(1, 108) if self.fragment else 65536

    def reset_input_buffer(self):
        self.buffer = b""

    def write(self, command):
        self.sent.append(command)
        self.buffer += self.ready if command == b"?\n" else self.stream
        return len(command)

    def read(self, n):
        if self.empty_reads:
            self.empty_reads -= 1
            return b""
        if not self.buffer:
            raise OSError("분리")
        block, self.buffer = self.buffer[:n], self.buffer[n:]
        return block

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def fixed_id(monkeypatch):
    monkeypatch.setattr(receiver.secrets, "token_hex", lambda n: "13a9bd04")


@pytest.mark.parametrize("fragment", [True, False])
def test_reference_split_and_join(store, condition, fragment):
    assert len(HEADER + BODY) == 8749
    port = Port(fragment=fragment)
    rx = Receiver.ready(port, Limits(boot=0))
    port.empty_reads = 3
    run = rx.acquire(store, condition)
    assert run.crc == 54644 and run.complete and run.status == "complete"
    assert run.count == 500 and run.max_late_us == 12 and run.led_us == 10_000_000
    assert port.sent == [b"?\n", b"S,13A9BD04\n"] and not port.closed
    folder = store.folder(run.run_id) / "raw"
    assert (folder / "serial.bin").read_bytes() == STREAM
    assert not list(folder.glob("*.partial"))
    assert store.run(run.run_id) == run
    saved = store.samples(run.run_id)
    assert len(saved) == 500 and saved[0].elapsed_us == 12
    assert saved[499].index == 499 and saved[499].elapsed_us == 9_980_012


def test_run_records_board_configuration(store, condition):
    run = Receiver(Port(), None).acquire(store, condition)
    saved = store.run(run.run_id)
    assert saved.protocol == 3 and saved.conditions.resistance == "10 kΩ"
    assert {
        "board": "Arduino UNO R3",
        "sensor": "FSR UX400 Short",
        "adc_pin": "A0",
        "led_pin": "D7",
        "passive_buzzer_pin": "D8",
        "tone_hz": 2000,
        "start_tone_ms": 120,
        "end_tone_ms": 400,
        "baud_rate": 117_647,
        "sample_rate_hz": 50,
        "interval_us": 20_000,
        "expected_count": 500,
        "duration_us": 10_000_000,
    }.items() <= saved.acquisition.items()


@pytest.mark.parametrize(
    "bad,reason",
    [
        (STREAM.replace(b"13A9BD04", b"00000000", 1), "BEGIN"),
        (STREAM.replace(b"BEGIN,3", b"BEGIN,2"), "규격"),
        (STREAM.replace(b"500,20000\n", b"500,20001\n"), "주기"),
        (STREAM.replace(b"500,20000\n", b"1000,20000\n"), "BEGIN"),
        (STREAM.replace(b"END,13A9BD04", b"END,11111111"), "ID"),
        (STREAM.replace(b"END,13A9BD04,500,", b"END,13A9BD04,499,"), "표본 수"),
        (STREAM.replace(b"54644\n", b"54645\n"), "CRC"),
        (STREAM.replace(b"D,0,12,0\n", b""), "누락"),
        (STREAM.replace(b"D,499,9980012,499\n", b""), "표본 수"),
        (HEADER + BODY + b"D,500,10000012,500\n" + END, "순번"),
        (STREAM.replace(b"D,1,", b"D,0,"), "중복"),
        (STREAM.replace(b"D,1,", b"D,3,"), "순서"),
        (STREAM.replace(b"D,1,20012", b"D,1,19999"), "시각"),
        (STREAM.replace(b"D,1,20012", b"D,1,40000"), "시각"),
        (STREAM.replace(b"D,0,12,0", b"D,0,12,1024"), "ADC"),
        (STREAM.replace(b"10000000,12", b"9980012,12"), "점등"),
        (STREAM.replace(b"10000000,12", b"10000000,13"), "최대"),
        (HEADER + BODY[:400], "분리"),
        (HEADER + BODY + END[:-1], "분리"),
        (HEADER + b"READY,3,NONE\n", "재시작"),
        (b"ERR,DUPLICATE\n", "DUPLICATE"),
        (b"ERR,FORMAT\n", "FORMAT"),
        (HEADER + END, "표본 수"),
    ],
    ids=lambda arg: "stream" if isinstance(arg, bytes) else arg,
)
def test_incomplete_preserves_bytes(store, condition, bad, reason):
    port = Port(bad)
    rx = Receiver(port, None)
    run = rx.acquire(store, condition)
    assert run.readonly and not run.complete and reason in run.reason
    assert store.run(run.run_id).status == "incomplete"
    raw = store.folder(run.run_id) / "raw"
    assert (raw / "serial.bin.partial").read_bytes() == bad
    assert not (raw / "adc.csv").exists()
    with pytest.raises(ValueError):
        store.save(run.run_id, Analysis())
    with pytest.raises(RuntimeError):
        rx.acquire(store, condition)
    assert port.sent == [b"S,13A9BD04\n"]


@pytest.mark.parametrize(
    "late,led,expected",
    [(2000, 10_002_000, "complete"), (2001, 10_000_000, "review"), (12, 9_997_999, "review")],
)
def test_timing_limits(store, condition, late, led, expected):
    data = HEADER + BODY.replace(b"D,0,12,", f"D,0,{late},".encode())
    port = Port(data + f"END,13A9BD04,500,{led},{late},{crc_hqx(data, 65535)}\n".encode())
    run = Receiver(port, None).acquire(store, condition)
    assert run.status == expected and run.complete


@pytest.mark.parametrize("end_at", [10.4, 10.6, None], ids=["buzzer", "extra-latency", "missing"])
def test_stream_waits_for_end_after_buzzer(store, condition, monkeypatch, end_at):
    # Simulated host arrival times include transport latency. Board timestamps do not.
    events = [(0.001, HEADER)]
    events.extend((i / 50 + 0.003, row) for i, row in enumerate(BODY.splitlines(keepends=True)))
    events.extend((t, b"") for t in (10.05, 10.20, 10.35))
    events.append((15.1, b"") if end_at is None else (end_at, END))
    incoming = iter(events)

    class StreamingPort(Port):
        now = 0.0

        def read(self, n):
            self.now, block = next(incoming)
            return block

    port = StreamingPort(fragment=False)
    monkeypatch.setattr(receiver, "time", SimpleNamespace(monotonic=lambda: port.now))
    waiting = []
    streamed = []

    def progress(samples, state):
        if 0 < len(samples) < 500 and not streamed:
            current = store.list_runs()[0]
            streamed.append((len(samples), len(store.samples(current.run_id))))
        elif len(samples) == 500 and port.now < 10.4:
            current = store.list_runs()[0]
            raw = store.folder(current.run_id) / "raw"
            waiting.append((state, current.complete, (raw / "serial.bin.partial").read_bytes()))

    run = Receiver(port, None).acquire(store, condition, progress)
    assert streamed and streamed[0][0] == streamed[0][1]
    assert waiting
    for state, complete, partial in waiting:
        assert "END 확인 대기" in state and not complete
        assert partial == HEADER + BODY
    assert port.sent == [b"S,13A9BD04\n"] and run.count == 500
    assert store.samples(run.run_id)[-1].elapsed_us == 9_980_012
    raw = store.folder(run.run_id) / "raw"
    if end_at is None:
        assert run.readonly and not run.complete and "시간 초과" in run.reason
        assert (raw / "serial.bin.partial").read_bytes() == HEADER + BODY
        assert not (raw / "adc.csv").exists()
    else:
        assert port.now == end_at and run.complete and run.status == "complete"
        assert run.led_us == 10_000_000 and (raw / "serial.bin").read_bytes() == STREAM


def test_open_waits_for_reset_before_ready(monkeypatch):
    import serial

    port = Port(ready=b"READY,3,NONE\n")
    opened = []
    waits = []

    def open_port(device, **options):
        opened.append((device, options))
        return port

    def boot(seconds):
        assert opened and not port.sent
        waits.append(seconds)
        port.buffer = b"startup noise\n"

    monkeypatch.setattr(serial, "Serial", open_port)
    monkeypatch.setattr(receiver.time, "sleep", boot)
    rx = receiver.connect("mock")
    [(device, config)] = opened
    assert device == "mock" and config["baudrate"] == 117_647
    assert (config["bytesize"], config["parity"], config["stopbits"]) == (8, "N", 1)
    assert waits == [2.0] and rx.last_id == "NONE" and port.sent == [b"?\n"]


def test_start_safety(store, condition, monkeypatch):
    seq = iter(["12345678", "13a9bd04"])
    monkeypatch.setattr(receiver.secrets, "token_hex", lambda n: next(seq))
    port = Port()
    rx = Receiver.ready(port, Limits(boot=0))
    with rx.lock, pytest.raises(RuntimeError):
        rx.acquire(store, condition)
    assert port.sent == [b"?\n"]
    assert rx.acquire(store, condition).transfer_id == "13A9BD04"
    assert port.sent == [b"?\n", b"S,13A9BD04\n"]
    with pytest.raises(InvalidStream):
        Receiver.ready(Port(ready=b"READY,2,NONE\n"), Limits(boot=0))


def test_writable_before_start(store, condition, monkeypatch):
    original = Path.open

    def fail(path, *args, **kwargs):
        if path.name == "adc.csv.partial":
            raise OSError("쓰기 실패")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail)
    port = Port()
    run = Receiver(port, None).acquire(store, condition)
    assert not port.sent and run.readonly and "쓰기 실패" in run.reason


def test_warning_and_total_timeout(store, condition, monkeypatch):
    port = Port(HEADER, fragment=False)
    times = iter([0, 0.1, 1.2, 15.1])
    monkeypatch.setattr(receiver, "time", SimpleNamespace(monotonic=lambda: next(times)))
    states = []

    def notify(samples, status):
        states.append(status)
        if status == "측정 중":
            port.empty_reads = 10

    run = Receiver(port, None).acquire(store, condition, notify)
    assert run.readonly and "전체 시간" in run.reason
    assert "입력 대기" in states


def test_header_timeout(store, condition, monkeypatch):
    times = iter([0, 3.1])
    monkeypatch.setattr(receiver, "time", SimpleNamespace(monotonic=lambda: next(times)))
    run = Receiver(Port(), None).acquire(store, condition)
    assert "BEGIN 대기" in run.reason and run.readonly
