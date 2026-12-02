import numpy as np
import pytest

from stream_engine import SlidingWindowTSE

SR = 16000


def identity(x):
    return x


def make_engine(fn=identity, **kw):
    kw.setdefault("window_s", 0.5)
    kw.setdefault("hop_s", 0.02)
    kw.setdefault("lookahead_s", 0.01)
    kw.setdefault("xfade_ms", 4.0)
    return SlidingWindowTSE(fn, SR, **kw)


@pytest.mark.parametrize("sr", [8000, 16000, 48000])
def test_algorithmic_latency_uses_configured_sample_rate(sr):
    eng = SlidingWindowTSE(
        identity, sr, window_s=1.0, hop_s=0.08, lookahead_s=0.16, xfade_ms=8.0
    )
    expected = 1000.0 * (eng.hop + eng.L + eng.xf) / sr
    assert eng.algorithmic_latency_ms == pytest.approx(expected)


def test_output_ends_on_a_whole_hop():
    eng = make_engine()
    x = np.zeros(SR + 123, np.float32)  # deliberately not a multiple of hop
    y = eng.push(x)
    assert len(y) == (len(x) // eng.hop) * eng.hop


def test_identity_model_is_delayed_passthrough():
    eng = make_engine()
    x = np.linspace(-0.5, 0.5, SR, dtype=np.float32)
    y = eng.push(x)

    delay = eng.L + eng.xf  # emitted slice starts this far before the newest hop
    np.testing.assert_allclose(y[delay:], x[: len(y) - delay], atol=1e-6)


def test_gain_is_preserved():
    eng = make_engine(lambda x: 0.25 * x)
    x = np.linspace(-0.5, 0.5, SR, dtype=np.float32)
    y = eng.push(x)

    delay = eng.L + eng.xf
    np.testing.assert_allclose(y[delay:], 0.25 * x[: len(y) - delay], atol=1e-6)


def test_silent_model_produces_silence():
    eng = make_engine(np.zeros_like)
    y = eng.push(np.ones(SR, np.float32))
    np.testing.assert_array_equal(y, np.zeros_like(y))


def test_short_window_is_clamped_to_hop_lookahead_and_fade():
    eng = make_engine(window_s=0.0)
    assert eng.W == eng.hop + eng.L + eng.xf
    assert eng.a == 0


def test_push_accepts_arbitrary_chunk_sizes():
    eng = make_engine()
    rng = np.random.default_rng(0)
    x = rng.normal(size=SR).astype(np.float32)
    outs = []
    i = 0
    for size in (1, 7, 480, 1, 1600, 333):
        outs.append(eng.push(x[i : i + size]))
        i += size
    y = np.concatenate(outs)
    # The engine buffers until a full hop is available; output must still be exact.
    delay = eng.L + eng.xf
    np.testing.assert_allclose(y[delay:], x[: len(y) - delay], atol=1e-6)
