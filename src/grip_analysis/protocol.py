"""Fixed board contract. Only the PC countdown precedes the start command."""

PROTOCOL_VERSION = 3
BAUD_RATE = 115_200
SAMPLE_RATE = 50
INTERVAL_US = 1_000_000 // SAMPLE_RATE
DURATION_S = 10
DURATION_US = DURATION_S * 1_000_000
SAMPLE_COUNT = DURATION_S * SAMPLE_RATE
ADC_MAX = 1023
TIMING_TOLERANCE_US = 2_000
COUNTDOWN_S = 3

BOARD = "Arduino UNO R3"
SENSOR = "FSR UX400 Short"
RESISTANCE = "10 kΩ"
ADC_PIN = "A0"
LED_PIN = "D7"
BUZZER_PIN = "D8"
TONE_HZ = 2_000
START_TONE_MS = 120
END_TONE_MS = 400


def acquisition_profile():
    """Record the configured setup independently of actual END measurements."""
    return {
        "board": BOARD,
        "sensor": SENSOR,
        "adc_pin": ADC_PIN,
        "adc_max": ADC_MAX,
        "led_pin": LED_PIN,
        "passive_buzzer_pin": BUZZER_PIN,
        "tone_hz": TONE_HZ,
        "start_tone_ms": START_TONE_MS,
        "end_tone_ms": END_TONE_MS,
        "baud_rate": BAUD_RATE,
        "serial_format": "8N1",
        "sample_rate_hz": SAMPLE_RATE,
        "interval_us": INTERVAL_US,
        "expected_count": SAMPLE_COUNT,
        "duration_us": DURATION_US,
    }
