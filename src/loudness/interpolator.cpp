/* See LICENSE file for copyright and license details. */

#include "interpolator.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <type_traits>

#include "loudness/defines.hpp"
#include "loudness/detail/interpolator-avx2.hpp"
#include "loudness/detail/interpolator-kernel.hpp"
#include "loudness/utils.hpp"

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace loudness {
    namespace {
        /* See peakKernel for a description of these */
        struct Scalar {
            using Vector = float;
            static constexpr std::size_t width = 1;

            static Vector broadcast(float value) { return value; }
            static Vector load(const float* src) { return *src; }
            static void store(float* dst, Vector a) { *dst = a; }
            static Vector add(Vector a, Vector b) { return a + b; }
            static Vector sub(Vector a, Vector b) { return a - b; }
            static Vector mul(Vector a, Vector b) { return a * b; }
            static Vector mulAdd(Vector a, Vector b, Vector c) { return a * b + c; }
            static Vector abs(Vector a) { return std::abs(a); }
            static Vector max(Vector a, Vector b) { return a > b ? a : b; }
            static int anyGreater(Vector a, Vector b) { return a > b; }
        };

#if defined(__SSE2_MATH__) || defined(_M_X64) || _M_IX86_FP >= 2
        /** Always available on x86-64 */
        struct Sse2 {
            using Vector = __m128;
            static constexpr std::size_t width = 4;

            static Vector broadcast(float value) { return _mm_set1_ps(value); }
            static Vector load(const float* src) { return _mm_loadu_ps(src); }
            static void store(float* dst, Vector a) { _mm_storeu_ps(dst, a); }
            static Vector add(Vector a, Vector b) { return _mm_add_ps(a, b); }
            static Vector sub(Vector a, Vector b) { return _mm_sub_ps(a, b); }
            static Vector mul(Vector a, Vector b) { return _mm_mul_ps(a, b); }
            static Vector mulAdd(Vector a, Vector b, Vector c) { return add(mul(a, b), c); }
            static Vector abs(Vector a) { return _mm_andnot_ps(_mm_set1_ps(-0.f), a); }
            static Vector max(Vector a, Vector b) { return _mm_max_ps(a, b); }
            static int anyGreater(Vector a, Vector b) { return _mm_movemask_ps(_mm_cmpgt_ps(a, b)); }
        };
        using DefaultOps = Sse2;
#elif defined(__aarch64__) || defined(_M_ARM64)
        /** Always available on 64-bit ARM */
        struct Neon {
            using Vector = float32x4_t;
            static constexpr std::size_t width = 4;

            static Vector broadcast(float value) { return vdupq_n_f32(value); }
            static Vector load(const float* src) { return vld1q_f32(src); }
            static void store(float* dst, Vector a) { vst1q_f32(dst, a); }
            static Vector add(Vector a, Vector b) { return vaddq_f32(a, b); }
            static Vector sub(Vector a, Vector b) { return vsubq_f32(a, b); }
            static Vector mul(Vector a, Vector b) { return vmulq_f32(a, b); }
            static Vector mulAdd(Vector a, Vector b, Vector c) { return vfmaq_f32(c, a, b); }
            static Vector abs(Vector a) { return vabsq_f32(a); }
            /* Unlike vmaxq_f32, this returns the number if one of them is NaN */
            static Vector max(Vector a, Vector b) { return vmaxnmq_f32(a, b); }
            static int anyGreater(Vector a, Vector b) { return vmaxvq_u32(vcgtq_f32(a, b)) != 0; }
        };
        using DefaultOps = Neon;
#else
        using DefaultOps = Scalar;
#endif

        /** The minimum number of frames for the SIMD kernels */
        constexpr std::size_t block_frames = 32;

        void findPeaks(const InterpolationFilter& filter, const float* src, std::size_t channels, std::size_t frames,
                       float* sample_peak, float* true_peak)
        {
            if (frames < block_frames) {
                detail::findPeaksWith<Scalar, 1>(filter, src, channels, frames, sample_peak, true_peak);
                return;
            }
#ifdef LOUDNESS_HAS_AVX2_KERNEL
            static const bool use_avx2 = detail::cpuSupportsAvx2();
            if (use_avx2) {
                detail::findPeaksAvx2(filter, src, channels, frames, sample_peak, true_peak);
                return;
            }
#endif
            detail::findPeaksWith<DefaultOps, block_frames / DefaultOps::width>(filter, src, channels, frames,
                                                                                sample_peak, true_peak);
        }
    }  // namespace

    InterpolationFilter::InterpolationFilter(unsigned int factor) : factor(factor), quarter_sum{}, quarter_difference{}
    {
        assert(factor == 2 || factor == 4);
        /* The value of the windowed sinc at a distance from its middle, given in units of 1 / factor samples */
        const auto tap = [factor](std::size_t distance) {
            const auto m = static_cast<double>(distance);
            const double window = 0.5 * (1 + std::cos(2 * std::numbers::pi * m / (taps - 1)));
            return sinc(m * std::numbers::pi / factor) * window;
        };

        /* Sums of the absolute values of the coefficients */
        double half_gain = 0.0;
        double half_outer_gain = 0.0;
        double quarter_gain = 0.0;
        double quarter_outer_gain = 0.0;
        for (std::size_t pair = 0; pair < numPairs(factor); ++pair) {
            const bool is_outer = pair >= inner_pairs;
            const double coefficient = tap(pair * factor + factor / 2);
            half[pair] = static_cast<float>(coefficient);
            half_gain += 2 * std::abs(coefficient);
            half_outer_gain += is_outer ? 2 * std::abs(coefficient) : 0.0;
            if (factor == 4) {
                const double near = tap(pair * factor + 1);
                const double far = tap(pair * factor + 3);
                quarter_sum[pair] = static_cast<float>((near + far) / 2);
                quarter_difference[pair] = static_cast<float>((near - far) / 2);
                quarter_gain += std::abs(near) + std::abs(far);
                quarter_outer_gain += is_outer ? std::abs(near) + std::abs(far) : 0.0;
            }
        }

        /* Much more than the rounding errors in the interpolated values */
        constexpr double margin = 1.00001;
        max_gain = static_cast<float>(std::max(half_gain, quarter_gain) * margin);
        half_scale = static_cast<float>(margin / (1.0 - half_outer_gain));
        quarter_scale = static_cast<float>(margin / (1.0 - quarter_outer_gain));
    }

    Interpolator::Interpolator(unsigned int factor, unsigned int channels)
        : filter_(factor),
          history_frames_(InterpolationFilter::history(factor)),
          history_(history_frames_ * channels),
          sample_peak_(channels),
          true_peak_(channels)
    {
        assert(channels <= max_channels);
    }

    double Interpolator::peak(std::size_t channel) const { return true_peak_[channel]; }

    double Interpolator::peak() const { return *std::max_element(true_peak_.cbegin(), true_peak_.cend()); }

    double Interpolator::samplePeak(std::size_t channel) const { return sample_peak_[channel]; }

    template <typename T>
    void Interpolator::process(const T* src, std::size_t frames)
    {
        process(src, frames, 0, sample_peak_.size());
    }

    template <typename T>
    void Interpolator::processChannel(const T* src, std::size_t frames, std::size_t channel)
    {
        process(src, frames, channel, 1);
    }

    template <typename T>
    void Interpolator::process(const T* src, std::size_t frames, std::size_t first_channel, std::size_t channels)
    {
        std::fill_n(sample_peak_.begin() + first_channel, channels, 0.f);
        std::fill_n(true_peak_.begin() + first_channel, channels, 0.f);
        if constexpr (std::is_same_v<T, float>) {
            addPeaks(src, frames, first_channel, channels);
        }
        else {
            /* Small enough to stay in the L1 cache, unless there are many channels */
            const std::size_t chunk_frames = std::max<std::size_t>(4096 / channels, 4 * block_frames);
            constexpr auto scale = static_cast<float>(1.0 / getScalingFactor<T>());
            std::vector<float> converted(std::min(chunk_frames, frames) * channels);
            for (std::size_t start = 0; start < frames; start += chunk_frames) {
                const std::size_t count = std::min(chunk_frames, frames - start);
                const T* chunk = src + start * channels;
                for (std::size_t i = 0; i < count * channels; ++i) {
                    /* The scale is a power of two, so this is only rounded once */
                    converted[i] = static_cast<float>(chunk[i]) * scale;
                }
                addPeaks(converted.data(), count, first_channel, channels);
            }
        }
    }

#define LOUDNESS_INSTANTIATE(T)                                         \
    template void Interpolator::process<T>(const T*, std::size_t); \
    template void Interpolator::processChannel<T>(const T*, std::size_t, std::size_t);
    LOUDNESS_INSTANTIATE(float)
    LOUDNESS_INSTANTIATE(double)
    LOUDNESS_INSTANTIATE(std::int16_t)
    LOUDNESS_INSTANTIATE(std::int32_t)
#undef LOUDNESS_INSTANTIATE

    void Interpolator::addPeaks(const float* src, std::size_t frames, std::size_t first_channel, std::size_t channels)
    {
        /* The filter needs contiguous audio, so the start has to be copied to where the history is. The rest can be
         * read from where it is, as long as there is enough of it left for the SIMD kernels. */
        constexpr std::size_t max_start_frames = 2 * block_frames;
        static_assert(block_frames >= InterpolationFilter::history(2));
        const std::size_t start_frames = frames < max_start_frames ? frames : block_frames;

        std::array<float, (InterpolationFilter::history(2) + max_start_frames) * max_channels> buffer;
        for (std::size_t c = 0; c < channels; ++c) {
            const float* history = history_.data() + (first_channel + c) * history_frames_;
            for (std::size_t i = 0; i < history_frames_; ++i) {
                buffer[i * channels + c] = history[i];
            }
        }
        float* start = buffer.data() + history_frames_ * channels;
        std::copy_n(src, start_frames * channels, start);

        float* true_peak = true_peak_.data() + first_channel;
        const auto add_peaks = [&](const float* audio, std::size_t count) {
            std::array<float, max_channels> sample_peak;
            findPeaks(filter_, audio, channels, count, sample_peak.data(), true_peak);
            for (std::size_t c = 0; c < channels; ++c) {
                float& maximum = sample_peak_[first_channel + c];
                maximum = std::max(maximum, sample_peak[c]);
            }
        };
        add_peaks(start, start_frames);
        if (frames > start_frames) {
            add_peaks(src + start_frames * channels, frames - start_frames);
        }

        /* If everything was copied, the new history is at the end of the buffer. It may contain some old history. */
        const float* end = frames > start_frames ? src + frames * channels : start + frames * channels;
        for (std::size_t c = 0; c < channels; ++c) {
            float* history = history_.data() + (first_channel + c) * history_frames_;
            for (std::size_t i = 0; i < history_frames_; ++i) {
                history[i] = *(end - (history_frames_ - i) * channels + c);
            }
        }
    }

    void findSamplePeaks(const float* src, std::size_t frames, std::size_t channels, float* sample_peak)
    {
        if (frames < block_frames) {
            detail::samplePeakKernel<Scalar, 1>(src, channels, frames, sample_peak);
            return;
        }
#ifdef LOUDNESS_HAS_AVX2_KERNEL
        static const bool use_avx2 = detail::cpuSupportsAvx2();
        if (use_avx2) {
            detail::findSamplePeaksAvx2(src, channels, frames, sample_peak);
            return;
        }
#endif
        detail::samplePeakKernel<DefaultOps, block_frames / DefaultOps::width>(src, channels, frames, sample_peak);
    }
}  // namespace loudness
