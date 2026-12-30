from pathlib import Path

import loudness
import numpy as np
import pytest
import soundfile

TEST_FIXTURES_PATH = Path(__file__).resolve().parent.parent / "test_fixtures"


def make_sine(frequency, sample_rate, phase_degrees, amplitude, duration=1.0):
    """Sine with a short fade in and out, to avoid overshoot at the edges."""
    n = int(duration * sample_rate)
    phase = 2 * np.pi * frequency * np.arange(n) / sample_rate
    sine = amplitude * np.sin(phase + np.deg2rad(phase_degrees))
    fade = np.linspace(0, 1, n // 10)
    sine[: len(fade)] *= fade
    sine[-len(fade) :] *= fade[::-1]
    return sine.astype(np.float32)


@pytest.mark.parametrize("sample_rate", [44100, 48000, 96000])
@pytest.mark.parametrize(
    "frequency_divisor,phase_degrees,amplitude,expected_dbtp",
    [
        # Based on EBU Tech 3341 test cases 15-19
        (4, 0.0, 0.5, -6.0),
        (4, 45.0, 0.5, -6.0),
        (6, 60.0, 0.5, -6.0),
        (8, 67.5, 0.5, -6.0),
        (4, 45.0, 1.41, 3.0),
    ],
)
def test_true_peak_ebu_tech_3341(
    sample_rate, frequency_divisor, phase_degrees, amplitude, expected_dbtp
):
    audio = make_sine(
        sample_rate / frequency_divisor, sample_rate, phase_degrees, amplitude
    )
    dbtp = loudness.true_peak(audio, sample_rate)
    assert expected_dbtp - 0.4 <= dbtp <= expected_dbtp + 0.2


def test_true_peak_exceeds_sample_peak():
    audio = make_sine(12000, 48000, phase_degrees=45.0, amplitude=1.0)
    sample_peak_db = 20 * np.log10(np.abs(audio).max())
    assert sample_peak_db == pytest.approx(-3.01, abs=0.01)
    assert loudness.true_peak(audio, 48000) == pytest.approx(0.0, abs=0.2)


def test_true_peak_no_oversampling_at_high_sample_rate():
    audio = make_sine(48000, 192000, phase_degrees=45.0, amplitude=1.0)
    sample_peak_db = 20 * np.log10(np.abs(audio).max())
    assert loudness.true_peak(audio, 192000) == pytest.approx(sample_peak_db)


# The short duration is processed in a single thread, the long one in multiple threads
@pytest.mark.parametrize("duration", [0.5, 5.0])
@pytest.mark.parametrize("loudest_channel", [0, 1, 2])
def test_true_peak_is_max_across_channels(duration, loudest_channel):
    amplitudes = [0.1, 0.1, 0.1]
    amplitudes[loudest_channel] = 0.5
    channels = [make_sine(12000, 48000, 45.0, a, duration) for a in amplitudes]
    audio = np.stack(channels, axis=1)
    dbtp = loudness.true_peak(audio, 48000)
    assert dbtp == loudness.true_peak(channels[loudest_channel], 48000)
    assert dbtp == pytest.approx(-6.0, abs=0.2)


def test_true_peak_short_audio():
    # Unlike integrated loudness, true peak does not need 400 ms
    assert loudness.true_peak(np.array([-0.5], dtype=np.float32), 48000) == (
        pytest.approx(-6.02, abs=0.01)
    )


@pytest.mark.parametrize("shape", [(48000,), (480000, 2)])
def test_silence(shape):
    audio = np.zeros(shape, dtype=np.float32)
    assert loudness.true_peak(audio, 48000) == -np.inf
    assert loudness.integrated_loudness_and_true_peak(audio, 48000) == (
        -np.inf,
        -np.inf,
    )


@pytest.mark.parametrize("shape", [(0,), (0, 2), (5000, 0), (2, 5000)])
def test_true_peak_invalid_shape(shape):
    with pytest.raises(ValueError):
        loudness.true_peak(np.zeros(shape, dtype=np.float32), 48000)


@pytest.mark.parametrize("sample_rate", [-1, 0, 3999, 3_000_000])
def test_true_peak_invalid_sample_rate(sample_rate):
    with pytest.raises(ValueError):
        loudness.true_peak(np.zeros((5000,), dtype=np.float32), sample_rate)


@pytest.mark.parametrize("filename", ["p286_011.wav", "perfect-alley1.ogg"])
@pytest.mark.parametrize("duration", [1.5, None])
def test_combined_equals_separate(filename, duration):
    audio, sample_rate = soundfile.read(TEST_FIXTURES_PATH / filename, dtype=np.float32)
    if duration is not None:
        audio = audio[: int(duration * sample_rate)]
    lufs, dbtp = loudness.integrated_loudness_and_true_peak(audio, sample_rate)
    assert lufs == loudness.integrated_loudness(audio, sample_rate)
    assert dbtp == loudness.true_peak(audio, sample_rate)


@pytest.mark.parametrize("num_channels", [1, 2, 6, 64])
def test_combined_equals_separate_noise(num_channels):
    rng = np.random.default_rng(42)
    audio = rng.uniform(-0.5, 0.5, (150_000, num_channels)).astype(np.float32)
    lufs, dbtp = loudness.integrated_loudness_and_true_peak(audio, 48000)
    assert lufs == loudness.integrated_loudness(audio, 48000)
    assert dbtp == loudness.true_peak(audio, 48000)


@pytest.mark.parametrize(
    "shape,sample_rate",
    [((15000,), 44100), ((25000, 65), 44100), ((5000,), 3999)],
)
def test_combined_invalid_input(shape, sample_rate):
    with pytest.raises(ValueError):
        loudness.integrated_loudness_and_true_peak(
            np.zeros(shape, dtype=np.float32), sample_rate
        )
