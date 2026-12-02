import numpy as np
import pytest

from resampler import StreamResampler


def test_identity_when_rates_match():
    rs = StreamResampler(16000, 16000)
    x = np.random.default_rng(0).normal(size=1000).astype(np.float32)
    np.testing.assert_array_equal(rs.process(x), x)


def test_empty_input_returns_empty_output():
    rs = StreamResampler(48000, 16000)
    y = rs.process(np.zeros(0, np.float32))
    assert y.size == 0


@pytest.mark.parametrize(
    "sr_in,sr_out", [(0, 16000), (16000, 0), (-48000, 16000), (16000, -16000)]
)
def test_non_positive_sample_rates_are_rejected(sr_in, sr_out):
    with pytest.raises(ValueError, match="positive"):
        StreamResampler(sr_in, sr_out)


@pytest.mark.parametrize("sr_in,sr_out", [(48000, 16000), (44100, 16000), (16000, 48000)])
def test_output_length_tracks_ratio(sr_in, sr_out):
    rs = StreamResampler(sr_in, sr_out)
    x = np.zeros(sr_in, np.float32)  # one second
    y = rs.process(x)
    # The windowed-sinc filter introduces `half` input samples of delay, so the
    # first call is short by that many output samples (plus rounding).
    warmup = np.ceil(10.0 / rs.cut) / rs.ratio
    assert abs(len(y) - sr_out) <= warmup + 2


def test_chunking_does_not_change_the_result():
    rng = np.random.default_rng(1)
    x = rng.normal(size=48000).astype(np.float32)

    whole = StreamResampler(48000, 16000).process(x)

    rs = StreamResampler(48000, 16000)
    parts = [rs.process(x[i : i + 777]) for i in range(0, len(x), 777)]
    chunked = np.concatenate(parts)

    np.testing.assert_allclose(chunked, whole, atol=1e-6)


@pytest.mark.parametrize("sr_in,sr_out", [(48000, 16000), (16000, 48000)])
def test_dc_level_is_preserved(sr_in, sr_out):
    rs = StreamResampler(sr_in, sr_out)
    y = rs.process(np.full(sr_in, 0.5, np.float32))
    # ignore the filter warm-up at each edge
    assert np.mean(y[100:-100]) == pytest.approx(0.5, abs=1e-3)


def test_sine_wave_keeps_its_rms():
    sr_in, sr_out, freq = 48000, 16000, 1000.0
    t = np.arange(sr_in) / sr_in
    x = np.sin(2 * np.pi * freq * t).astype(np.float32)
    y = StreamResampler(sr_in, sr_out).process(x)
    rms = np.sqrt(np.mean(y[100:-100] ** 2))
    assert rms == pytest.approx(1 / np.sqrt(2), abs=1e-2)


def test_streaming_state_is_independent_between_instances():
    a = StreamResampler(48000, 16000)
    b = StreamResampler(48000, 16000)
    x = np.random.default_rng(2).normal(size=4800).astype(np.float32)
    ya = a.process(x)
    yb = b.process(x)
    np.testing.assert_array_equal(ya, yb)
