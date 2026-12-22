import os
from fractions import Fraction

import pytest

from grip_analysis.demo import display
from grip_analysis.domain import Conditions
from grip_analysis.qt_runtime import prepare_plugins
from grip_analysis.storage import Store

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_plugin_dir = prepare_plugins()


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "test-only")


@pytest.fixture
def condition():
    return Conditions("test", "10 kΩ", "5 V", "A")


@pytest.fixture
def clip(tmp_path):
    import av
    import numpy as np

    path = tmp_path / "synthetic.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=60)
        stream.codec_context.width, stream.codec_context.height = 440, 240
        stream.codec_context.pix_fmt = "yuv420p"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        for i in range(60):
            image = np.full((240, 440, 3), 100, dtype=np.uint8)
            image[40:200, 40:400] = display([0, 0.1, 0.3, 0.5, 0.5, 1.0, 1.5, 1.7][i // 8], 4)
            image[6:28, 8:28] = 240 if 6 <= i < 55 else 0
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts = 100 + i * 16 + i // 4 * 3
            frame.time_base = Fraction(1, 1000)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return path
