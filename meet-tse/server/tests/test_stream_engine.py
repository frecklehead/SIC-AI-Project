import numpy as np
import pytest

from stream_engine import SlidingWindowTSE


def identity(x):
    return x


@pytest.mark.parametrize("sr", [8000, 16000, 48000])
def test_algorithmic_latency_uses_configured_sample_rate(sr):
    eng = SlidingWindowTSE(
        identity, sr, window_s=1.0, hop_s=0.08, lookahead_s=0.16, xfade_ms=8.0
    )
    expected = 1000.0 * (eng.hop + eng.L + eng.xf) / sr
    assert eng.algorithmic_latency_ms == pytest.approx(expected)
