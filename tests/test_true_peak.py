import loudness
import numpy as np
import pytest


def make_sine(frequency, sample_rate, phase_degrees, amplitude, duration=1.0):
    """Sine with a short fade in and out, to avoid overshoot at the edges."""
    n = int(duration * sample_rate)
    phase = 2 * np.pi * frequency * np.arange(n) / sample_rate
    sine = amplitude * np.sin(phase + np.deg2rad(phase_degrees))
    fade = np.linspace(0, 1, n // 10)
    sine[: len(fade)] *= fade
    sine[-len(fade) :] *= fade[::-1]
    return sine.astype(np.float32)


def reference_true_peak(audio, sample_rate):
    """Straightforward double precision implementation, with a 49-tap windowed sinc"""
    factor = 4 if sample_rate < 96000 else 2
    distance = np.arange(-24, 25)
    taps = np.sinc(distance / factor) * (0.5 + 0.5 * np.cos(np.pi * distance / 24))
    audio = audio.astype(np.float64)
    peak = np.abs(audio).max()
    for channel in audio.T:
        for phase in range(1, factor):
            interpolated = np.convolve(channel, taps[phase::factor])[: len(channel)]
            peak = max(peak, np.abs(interpolated).max())
    return 20 * np.log10(peak)


# Audio is processed in blocks of 32 frames, and shorter audio is handled separately
@pytest.mark.parametrize("num_frames", [1, 11, 12, 23, 31, 32, 33, 63, 64, 65, 1000])
@pytest.mark.parametrize("num_channels", [1, 2, 3, 6, 64])
@pytest.mark.parametrize("sample_rate", [48000, 96000])
def test_true_peak_matches_reference(num_frames, num_channels, sample_rate):
    rng = np.random.default_rng(num_frames)
    noise = rng.uniform(-1, 1, (num_frames, num_channels)).astype(np.float32)
    # The gain changes over time, so that some parts are much louder than others
    noise *= 10 ** rng.uniform(-2, 0, (num_frames // 50 + 1, 1)).astype(
        np.float32
    ).repeat(50, axis=0)[:num_frames]
    expected = pytest.approx(reference_true_peak(noise, sample_rate), abs=1e-5)
    assert loudness.true_peak(noise, sample_rate) == expected
    # Channels-first memory layout
    assert loudness.true_peak(np.asfortranarray(noise), sample_rate) == expected


@pytest.mark.parametrize("sample_rate", [48000, 96000])
@pytest.mark.parametrize("num_channels", [1, 2, 3])
def test_true_peak_is_found_at_any_position(sample_rate, num_channels):
    """The true peak is between two samples, in audio that is otherwise quiet"""
    for position in range(150):
        audio = np.full((170, num_channels), 0.1, dtype=np.float32)
        audio[position : position + 2, position % num_channels] = 0.5
        expected = reference_true_peak(audio, sample_rate)
        assert expected > -5.0
        assert loudness.true_peak(audio, sample_rate) == pytest.approx(
            expected, abs=1e-5
        )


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
    assert loudness.integrated_loudness(audio, 48000) == -np.inf


@pytest.mark.parametrize("shape", [(0,), (0, 2), (5000, 0), (2, 5000)])
def test_true_peak_invalid_shape(shape):
    with pytest.raises(ValueError):
        loudness.true_peak(np.zeros(shape, dtype=np.float32), 48000)


@pytest.mark.parametrize("sample_rate", [-1, 0, 3999, 3_000_000])
def test_true_peak_invalid_sample_rate(sample_rate):
    with pytest.raises(ValueError):
        loudness.true_peak(np.zeros((5000,), dtype=np.float32), sample_rate)
