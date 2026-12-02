import numpy as np

from speaker_encoder import energy_vad


def tone(freq=440.0, seconds=1.0, sr=16000, amp=0.1):
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_mask_has_the_same_length_as_the_signal():
    x = tone(seconds=0.5)
    assert energy_vad(x).shape == x.shape


def test_input_shorter_than_one_frame_is_kept():
    x = np.zeros(10, np.float32)  # 25 ms frame at 16 kHz is 400 samples
    assert energy_vad(x).all()


def test_silence_is_not_speech():
    x = np.zeros(16000, np.float32)
    assert not energy_vad(x).any()


def test_constant_tone_is_detected_as_speech():
    x = tone()
    mask = energy_vad(x)
    assert mask.mean() > 0.95


def test_hang_frames_extend_the_mask_after_a_burst():
    sr = 16000
    x = np.zeros(sr, np.float32)
    x[: int(0.1 * sr)] = tone(seconds=0.1, sr=sr)

    without_hang = energy_vad(x, hang_frames=0)
    with_hang = energy_vad(x, hang_frames=10)

    assert without_hang.any()
    # 10 hanging frames at a 10 ms hop add roughly 100 ms of mask.
    extra = with_hang.sum() - without_hang.sum()
    assert 0.5 * 0.1 * sr <= extra <= 1.5 * 0.1 * sr


def test_custom_sample_rate_and_frame_size_are_respected():
    x = tone(seconds=1.0, sr=8000)
    mask = energy_vad(x, sr=8000, frame_ms=32, hop_ms=16)
    assert mask.shape == x.shape
    assert mask.mean() > 0.9
