#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "loudness/meter.hpp"

namespace py = pybind11;
using Mode  = loudness::Mode;

constexpr double kMinDurationSec = 0.4;

/* Below this number of samples (frames * channels), starting threads costs more than it saves */
constexpr std::size_t kMinSamplesForThreading = 100'000;

using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
/* Accepts any memory layout without copying */
using StridedFloatArray = py::array_t<float, py::array::forcecast>;

struct AudioView {
    const float *data;
    std::size_t frames;
    unsigned int channels;

    [[nodiscard]] bool worth_threading() const
    {
        return frames * channels >= kMinSamplesForThreading;
    }
};

/* The returned view is only valid for as long as samples is alive. Its data is interleaved if Array is FloatArray. */
template <class Array>
AudioView get_audio_view(const Array &samples)
{
    if (samples.ndim() != 1 && samples.ndim() != 2)
        throw std::runtime_error(
            "samples must be 1D (mono) or 2D (samples, channels)");

    return {
        .data = samples.data(),
        .frames = static_cast<std::size_t>(samples.shape(0)),
        .channels = (samples.ndim() == 2)
            ? static_cast<unsigned int>(samples.shape(1)) : 1U};
}

void check_min_duration(const AudioView &audio, int sample_rate)
{
    const double duration_sec = static_cast<double>(audio.frames) / sample_rate;
    if (duration_sec < kMinDurationSec)
        throw py::value_error("audio too short: need at least "
                              + std::to_string(kMinDurationSec*1000) + " ms, got "
                              + std::to_string(duration_sec*1000) + " ms");
}

template <Mode mode>
loudness::Meter<mode> make_meter(const AudioView &audio, int sample_rate)
{
    return {loudness::NumChannels(static_cast<int>(audio.channels)),
            loudness::Samplerate(static_cast<long>(sample_rate))};
}

/* Convert linear amplitude to decibels. Digital silence becomes -inf. */
double to_decibels(double amplitude)
{
    return amplitude > 0.0 ? 20.0 * std::log10(amplitude) : -HUGE_VAL;
}

/**
 * Compute integrated loudness (LUFS) for a mono or interleaved buffer.
 *
 * samples: float32 NumPy array with shape (samples,) or (samples, channels)
 * sample_rate: sample rate in Hz
 *
 * Returns LUFS as double
 */
double integrated_loudness(const StridedFloatArray &samples, int sample_rate)
{
    const auto audio = get_audio_view(samples);
    check_min_duration(audio, sample_rate);

    auto meter = make_meter<Mode::EBU_I | Mode::Histogram>(audio, sample_rate);
    if (audio.channels > 1 && samples.strides(0) == sizeof(float)) {
        // The samples of each channel are next to each other. This is typical for transposed arrays that had the
        // shape (channels, samples). Making them interleaved would take longer than calculating the loudness.
        std::vector<const float *> channels;
        for (unsigned int c = 0; c < audio.channels; ++c)
            channels.push_back(samples.data(0, c));
        meter.addFrames(channels.data(), audio.frames);
    }
    else {
        // Only makes a copy if the samples are not interleaved already
        const FloatArray interleaved(samples);
        meter.addFrames(interleaved.data(), audio.frames);
    }
    return meter.loudnessGlobal();
}

/**
 * Compute the maximum true peak (dBTP) across all channels.
 */
double true_peak(const FloatArray &samples, int sample_rate)
{
    const auto audio = get_audio_view(samples);
    if (audio.frames == 0)
        throw py::value_error("samples must not be empty");

    auto meter = make_meter<Mode::TruePeak>(audio, sample_rate);
    // The work is divided by channel, so threads do not help for mono
    if (audio.channels > 1 && audio.worth_threading())
        meter.addFramesMT(audio.data, audio.frames);
    else
        meter.addFrames(audio.data, audio.frames);
    return to_decibels(meter.truePeak());
}

/**
 * Compute integrated loudness (LUFS) and maximum true peak (dBTP).
 *
 * The loudness and the true peak of each channel are calculated in parallel.
 */
std::pair<double, double> integrated_loudness_and_true_peak(
    const FloatArray &samples, int sample_rate)
{
    const auto audio = get_audio_view(samples);
    check_min_duration(audio, sample_rate);

    auto meter = make_meter<Mode::EBU_I | Mode::Histogram | Mode::TruePeak>(
        audio, sample_rate);
    if (audio.worth_threading())
        meter.addFramesMT(audio.data, audio.frames);
    else
        meter.addFrames(audio.data, audio.frames);
    return {meter.loudnessGlobal(), to_decibels(meter.truePeak())};
}

PYBIND11_MODULE(loudness, m)
{
    m.doc() = "Python bindings for libloudness, for calculating integrated loudness in LUFS and true peak in dBTP (ITU BS.1770 / EBU R 128).";
    m.def("integrated_loudness", &integrated_loudness,
          py::arg("samples"), py::arg("sample_rate"),
          R"pbdoc(
Compute EBU‑R128 integrated loudness (LUFS).

Parameters
----------
samples: numpy.ndarray float32
    Mono 1D array (n_samples) or
    interleaved 2D array (n_samples, n_channels).
sample_rate: int
    Sample rate in hertz.

Returns
-------
float
    Integrated loudness in LUFS.

Raises
------
ValueError
    If the audio is too short (<400 ms), has too many channels (>64), or the sample_rate is outside the supported range (4000-2822400 Hz).
)pbdoc");
    m.def("true_peak", &true_peak,
          py::arg("samples"), py::arg("sample_rate"),
          R"pbdoc(
Compute the maximum true peak (dBTP) across all channels.

The true peak is estimated by oversampling: 4x for sample rates below 96000 Hz
and 2x for sample rates below 192000 Hz. At higher sample rates, there is no
oversampling, so the result is the sample peak.

May use multiple threads if there is more than one channel.

Parameters
----------
samples: numpy.ndarray float32
    Mono 1D array (n_samples) or
    interleaved 2D array (n_samples, n_channels).
sample_rate: int
    Sample rate in hertz.

Returns
-------
float
    Maximum true peak in dBTP, where 0 dBTP corresponds to an amplitude of 1.0.
    -inf if the audio is digital silence.

Raises
------
ValueError
    If the audio is empty, has too many channels (>64), or the sample_rate is outside the supported range (4000-2822400 Hz).
)pbdoc");
    m.def("integrated_loudness_and_true_peak", &integrated_loudness_and_true_peak,
          py::arg("samples"), py::arg("sample_rate"),
          R"pbdoc(
Compute integrated loudness (LUFS) and maximum true peak (dBTP) in one go.

Gives the same results as integrated_loudness and true_peak, but is faster than
calling both, except for very short audio, because the calculations run in
parallel on multiple threads.

Parameters
----------
samples: numpy.ndarray float32
    Mono 1D array (n_samples) or
    interleaved 2D array (n_samples, n_channels).
sample_rate: int
    Sample rate in hertz.

Returns
-------
tuple[float, float]
    Integrated loudness in LUFS and maximum true peak in dBTP.

Raises
------
ValueError
    If the audio is too short (<400 ms), has too many channels (>64), or the sample_rate is outside the supported range (4000-2822400 Hz).
)pbdoc");
}
