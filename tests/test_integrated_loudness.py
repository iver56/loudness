import math
from pathlib import Path

import numpy as np
import loudness
import pytest
import soundfile

TEST_FIXTURES_PATH = Path(__file__).resolve().parent.parent / "test_fixtures"


def k_weight(x, sample_rate):
    """Straightforward implementation of the two BS.1770 filter stages"""
    k = math.tan(math.pi * 1681.974450955533 / sample_rate)
    q = 0.7071752369554196
    vh = 10 ** (3.999843853973347 / 20)
    vb = vh**0.4996667741545416
    a0 = 1 + k / q + k * k
    shelf = (
        [
            (vh + vb * k / q + k * k) / a0,
            2 * (k * k - vh) / a0,
            (vh - vb * k / q + k * k) / a0,
        ],
        [2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0],
    )
    k = math.tan(math.pi * 38.13547087602444 / sample_rate)
    q = 0.5003270373238773
    a0 = 1 + k / q + k * k
    highpass = ([1, -2, 1], [2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0])
    for b, a in (shelf, highpass):
        y = []
        x1 = x2 = y1 = y2 = 0.0
        for x0 in x:
            y0 = b[0] * x0 + b[1] * x1 + b[2] * x2 - a[0] * y1 - a[1] * y2
            y.append(y0)
            x2, x1, y2, y1 = x1, x0, y1, y0
        x = y
    return np.array(x)


def reference_integrated_loudness(audio, sample_rate):
    """BS.1770 with a histogram that has 0.1 LU wide bins, for sample rates divisible by 10"""
    hop = sample_rate // 10
    filtered = np.stack([k_weight(c.tolist(), sample_rate) for c in audio.T])
    num_hops = filtered.shape[1] // hop
    energies = (filtered[:, : num_hops * hop] ** 2).sum(axis=0).reshape(num_hops, hop)
    blocks = np.convolve(energies.sum(axis=1), np.ones(4), mode="valid") / (4 * hop)
    levels = 10 * np.log10(blocks) - 0.691
    bins = np.floor((levels[levels >= -70] + 70) / 0.1)
    energies = 10 ** ((bins * 0.1 - 70 + 0.05 + 0.691) / 10)
    gated = energies[energies >= 0.1 * energies.mean()]
    return 10 * np.log10(gated.mean()) - 0.691


def make_noise(num_frames, num_channels, sample_rate):
    """Noise with a DC offset, and a level that varies between -46 dB and 0 dB"""
    rng = np.random.default_rng(num_frames)
    level = 10 ** (-1.15 * (1 + np.sin(1.7 * np.arange(num_frames) / sample_rate)))
    noise = rng.uniform(-0.8, 0.8, (num_frames, num_channels)) + 0.1
    return (noise * level[:, np.newaxis]).astype(np.float32)


def test_mono():
    audio, sample_rate = soundfile.read(
        TEST_FIXTURES_PATH / "p286_011.wav", dtype=np.float32
    )
    assert audio.ndim == 1
    lufs = loudness.integrated_loudness(audio, sample_rate)
    assert lufs == pytest.approx(-23.05, abs=0.1)


def test_stereo():
    audio, sample_rate = soundfile.read(
        TEST_FIXTURES_PATH / "perfect-alley1.ogg", dtype=np.float32
    )
    lufs = loudness.integrated_loudness(audio, sample_rate)
    assert lufs == pytest.approx(-20.82, abs=0.1)


def test_stereo_wrong_dimension_ordering():
    samples_channels_first = np.zeros((2, 5000), dtype=np.float32)
    with pytest.raises(ValueError):
        loudness.integrated_loudness(samples_channels_first, 44100)


def test_too_low_sample_rate():
    samples = np.zeros((5000,), dtype=np.float32)
    with pytest.raises(ValueError):
        loudness.integrated_loudness(samples, 4)


@pytest.mark.parametrize("sample_rate", [16, 17, 145, 3999])
def test_sample_rate_just_below_minimum(sample_rate):
    # 16 and 17 Hz used to cause a heap buffer overflow
    samples = np.zeros((5000,), dtype=np.float32)
    with pytest.raises(ValueError):
        loudness.integrated_loudness(samples, sample_rate)


def test_minimum_sample_rate():
    samples = np.tile(np.array([0.5, -0.5], dtype=np.float32), 50_000)
    assert np.isfinite(loudness.integrated_loudness(samples, 4000))


def test_too_high_sample_rate():
    samples = np.zeros((1_250_000,), dtype=np.float32)
    with pytest.raises(ValueError):
        loudness.integrated_loudness(samples, 3_000_000)


def test_too_short_audio_duration():
    sample_rate = 44100
    duration = 0.35
    num_samples = int(sample_rate * duration)
    samples = np.ones((num_samples,), dtype=np.float32)
    with pytest.raises(ValueError):
        loudness.integrated_loudness(samples, 44100)


def test_too_many_channels():
    samples = np.zeros((25000, 65), dtype=np.float32)
    with pytest.raises(ValueError):
        loudness.integrated_loudness(samples, 44100)


# The number of 100 ms subblocks decides how the audio is divided into segments that are filtered in parallel
@pytest.mark.parametrize("num_channels", [1, 2, 3])
@pytest.mark.parametrize("duration", [0.4, 0.5, 0.69, 0.7, 1.0, 1.15, 7.3])
def test_matches_reference(duration, num_channels):
    sample_rate = 8000
    audio = make_noise(round(duration * sample_rate), num_channels, sample_rate)
    lufs = loudness.integrated_loudness(audio, sample_rate)
    expected = reference_integrated_loudness(audio, sample_rate)
    assert lufs == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize(
    "segments",
    [
        # Based on EBU Tech 3341 test cases 3-5
        [(10, -36), (60, -23), (10, -36)],
        [(10, -72), (10, -36), (60, -23), (10, -36), (10, -72)],
        [(20, -26), (20.1, -20), (20, -26)],
    ],
)
def test_gating_ebu_tech_3341(segments):
    sample_rate = 48000
    level = np.concatenate(
        [
            np.full(round(duration * sample_rate), 10 ** (db / 20))
            for duration, db in segments
        ]
    )
    sine = level * np.sin(2 * np.pi * 1000 * np.arange(len(level)) / sample_rate)
    stereo = np.stack([sine, sine], axis=1).astype(np.float32)
    assert loudness.integrated_loudness(stereo, sample_rate) == pytest.approx(
        -23, abs=0.1
    )


@pytest.mark.parametrize("num_channels", [2, 6])
def test_memory_layout_does_not_matter(num_channels):
    sample_rate = 44100
    audio = make_noise(200_000, num_channels, sample_rate)
    lufs = loudness.integrated_loudness(audio, sample_rate)

    channels_first = np.ascontiguousarray(audio.T)
    assert loudness.integrated_loudness(channels_first.T, sample_rate) == lufs
    assert (
        loudness.integrated_loudness(channels_first.T.astype(np.float64), sample_rate)
        == lufs
    )
    assert (
        loudness.integrated_loudness(np.repeat(audio, 2, axis=0)[::2], sample_rate)
        == lufs
    )
    assert (
        loudness.integrated_loudness(np.repeat(audio, 2, axis=1)[:, ::2], sample_rate)
        == lufs
    )
    assert loudness.integrated_loudness(channels_first[::-1].T, sample_rate) == (
        loudness.integrated_loudness(audio[:, ::-1].copy(), sample_rate)
    )


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_nothing_is_measured_after_non_finite_sample(value):
    sample_rate = 48000
    audio = make_noise(10 * sample_rate, 1, sample_rate)[:, 0]
    expected = loudness.integrated_loudness(audio[: 3 * sample_rate], sample_rate)
    audio[3 * sample_rate] = value
    assert loudness.integrated_loudness(audio, sample_rate) == expected


def test_audio_after_extremely_loud_sample():
    # The filter rings for so long that the segments of the audio can not be filtered independently
    sample_rate = 8000
    audio = make_noise(5 * sample_rate, 1, sample_rate)
    audio[2 * sample_rate] = 1e30
    # The highest bin of the histogram is just below 30 LUFS. All blocks that are affected by the sample end up there,
    # so the relative gate excludes everything else.
    assert loudness.integrated_loudness(audio, sample_rate) == pytest.approx(
        29.95, abs=1e-6
    )
