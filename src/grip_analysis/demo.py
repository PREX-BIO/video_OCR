"""A simulated board and display for the demo, isolated from measurements."""

import math
from binascii import crc_hqx

import numpy as np

from .domain import Analysis, Conditions, Edit, Reading, Sync
from .ocr import CENTERS, PATTERNS, decode_lcd
from .protocol import (
    DURATION_S,
    DURATION_US,
    INTERVAL_US,
    PROTOCOL_VERSION,
    RESISTANCE,
    SAMPLE_COUNT,
    SENSOR,
)
from .receiver import Receiver

LED_ON_S = 2
LED_OFF_S = LED_ON_S + DURATION_S
LAG_MS = 100
MID_READING_S = LED_ON_S + DURATION_S / 2 + LAG_MS / 1000
DISPLAY_PERIOD_S = 0.1234
VIDEO_FPS = 60


class SimulatedPort:
    name = "합성 포트"

    def __init__(self):
        self.data = bytearray()

    def write(self, command):
        txid = command.decode().strip().split(",")[1]
        self.data.extend(f"BEGIN,{PROTOCOL_VERSION},{txid},{SAMPLE_COUNT},{INTERVAL_US}\n".encode())
        midpoint = SAMPLE_COUNT // 2
        for i in range(SAMPLE_COUNT):
            value = round(
                642 + (i - midpoint) * 0.65 + 1.8 * math.sin(i * 0.71) + 1.2 * math.sin(i * 0.14)
            )
            if abs(i - midpoint) <= 2:
                value = [640, 641, 642, 644, 643][i - midpoint + 2]
            self.data.extend(f"D,{i},{i * INTERVAL_US + 12},{value}\n".encode())
        crc = crc_hqx(self.data, 0xFFFF)
        self.data.extend(f"END,{txid},{SAMPLE_COUNT},{DURATION_US},12,{crc}\n".encode())
        return len(command)

    @property
    def in_waiting(self):
        return min(len(self.data), 317)

    def read(self, n):
        block = bytes(self.data[:n])
        del self.data[:n]
        return block


def display(kg, digits=3):
    text = f"{kg:.2f}".replace(".", "")
    text = text.rjust(digits)
    image = np.full((160, len(text) * 90, 3), [212, 241, 231], dtype=np.uint8)
    for i, d in enumerate(text):
        if d == " ":
            continue
        for j, (x, y) in enumerate(CENTERS):
            if PATTERNS[int(d)][j] == "1":
                cx, cy = round((i + x) * 90), round(y * 160)
                a, b = (19, 6) if j in (0, 3, 6) else (6, 28)
                image[cy - b : cy + b, cx - a : cx + a] = (24, 79, 69)
    image[149:159, -190:-181] = (24, 79, 69)
    return image


def create_demo(store):
    run = Receiver(SimulatedPort(), None).acquire(
        store, Conditions(SENSOR, RESISTANCE, "5 V", "합성 A0"), synthetic=True
    )
    a = Analysis(Sync(LED_ON_S, LED_OFF_S, LAG_MS, period=DISPLAY_PERIOD_S))
    for i in range(-16, 17):
        t = MID_READING_S + i * DISPLAY_PERIOD_S
        kg = round(3 + i * 0.05, 2)
        obs = decode_lcd(display(kg), 3)
        reading = Reading(
            round(t * VIDEO_FPS), t, kg, f"합성 LCD · 획 대비 {obs.contrasts}", text=obs.text
        )
        a.readings.append(reading)
        a.edits.append(Edit(reading.reading_id, "approve"))
    store.save(run.run_id, a)
    return run


class DemoMovie:
    """Virtual 60 Hz display timeline for the demo's frame navigator."""

    times = tuple(i / VIDEO_FPS for i in range((LED_OFF_S + 2) * VIDEO_FPS + 1))

    @staticmethod
    def kg(index):
        slot = min(16, math.floor((index / VIDEO_FPS - MID_READING_S) / DISPLAY_PERIOD_S + 0.5))
        return round(3 + slot * 0.05, 2) if slot >= -16 else 0

    def at(self, index, rotation=0):
        image = np.full((330, 560, 3), [25, 50, 69], dtype=np.uint8)
        image[85:245, 145:415] = display(self.kg(index))
        on = LED_ON_S <= self.times[index] < LED_OFF_S
        image[25:55, 40:70] = (255, 190, 80) if on else (46, 65, 72)
        return np.ascontiguousarray(np.rot90(image, -rotation // 90))
