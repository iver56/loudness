/* See LICENSE file for copyright and license details. */

#ifndef LIBLOUDNESS_INTERPOLATOR_KERNEL_HPP
#define LIBLOUDNESS_INTERPOLATOR_KERNEL_HPP

#include <cstddef>

#include "loudness/defines.hpp"
#include "loudness/interpolator.hpp"

namespace loudness::detail {
    /* The kernel is compiled once per instruction set. The anonymous namespace keeps those versions apart. For the same
     * reason, do not use any inline functions from the standard library here: the linker keeps only one version of
     * those, and that may be the one that does not run on older CPUs. */
    namespace {
        template <class Ops>
        struct InterpolationSums {
            typename Ops::Vector half;
            typename Ops::Vector quarter_sum;
            typename Ops::Vector quarter_difference;
        };

        /**
         * @brief Add the contributions of the tap pairs in [begin, end)
         *
         * Goes from the outside to the inside, which means from small to large, to keep the rounding errors small.
         */
        template <class Ops, unsigned int factor, std::size_t begin, std::size_t end>
        void addTapPairs(const InterpolationFilter& filter, const float* newest, std::size_t channels,
                         InterpolationSums<Ops>& sums)
        {
            if constexpr (begin < end) {
                using Vector = typename Ops::Vector;
                constexpr std::size_t pairs = InterpolationFilter::numPairs(factor);
                constexpr std::size_t pair = end - 1;
                const Vector later = Ops::load(newest - (pairs - 1 - pair) * channels);
                const Vector earlier = Ops::load(newest - (pairs + pair) * channels);
                const Vector added = Ops::add(later, earlier);
                sums.half = Ops::mulAdd(added, Ops::broadcast(filter.half[pair]), sums.half);
                if constexpr (factor == 4) {
                    sums.quarter_sum = Ops::mulAdd(added, Ops::broadcast(filter.quarter_sum[pair]), sums.quarter_sum);
                    sums.quarter_difference =
                        Ops::mulAdd(Ops::sub(later, earlier), Ops::broadcast(filter.quarter_difference[pair]),
                                    sums.quarter_difference);
                }
                addTapPairs<Ops, factor, begin, end - 1>(filter, newest, channels, sums);
            }
        }

        /** @brief Make all lanes that belong to the same channel equal to the maximum of those lanes */
        template <class Ops>
        void shareMaximum(typename Ops::Vector* vectors, std::size_t channels, float* maximum)
        {
            float lanes[max_channels * Ops::width];
            for (std::size_t v = 0; v < channels; ++v) {
                Ops::store(lanes + v * Ops::width, vectors[v]);
            }
            for (std::size_t c = 0; c < channels; ++c) {
                maximum[c] = 0.f;
                for (std::size_t i = c; i < channels * Ops::width; i += channels) {
                    if (lanes[i] > maximum[c]) maximum[c] = lanes[i];
                }
                for (std::size_t i = c; i < channels * Ops::width; i += channels) {
                    lanes[i] = maximum[c];
                }
            }
            for (std::size_t v = 0; v < channels; ++v) {
                vectors[v] = Ops::load(lanes + v * Ops::width);
            }
        }

        /**
         * @brief Find sample peaks and true peaks in interleaved audio
         *
         * Ops defines the instruction set, like in kFilterKernel. Ops::max(a, b) has to return b if a is NaN.
         *
         * Interleaved audio is treated as one signal, where the filter taps are num_channels samples apart. That way,
         * there is no need to deinterleave. With n channels, every n consecutive vectors contain the same number of
         * samples from each channel, so the state consists of n vectors.
         *
         * Interpolation is only needed where it may give a new maximum. Most of the time, it is possible to rule that
         * out with far less work, because the filter has a limited gain. That does not affect the result.
         *
         * NB! Critical inner loop, benchmark when modifying anything
         *
         * @tparam fixed_channels The number of channels if known at compile time, otherwise 0. This is for speed only.
         * @tparam vectors        The number of vectors per channel in a block
         * @param src         The first sample. There must be InterpolationFilter::history(factor) frames before it.
         * @param frames      Must be at least vectors * Ops::width
         * @param sample_peak Output, one per channel
         * @param true_peak   Input and output, one per channel. The maximum of this, the samples and the interpolated
         *                    values.
         */
        template <class Ops, unsigned int factor, std::size_t fixed_channels, std::size_t vectors>
        void peakKernel(const InterpolationFilter& filter, const float* src, std::size_t num_channels,
                        std::size_t frames, float* sample_peak, float* true_peak)
        {
            using Vector = typename Ops::Vector;
            constexpr std::size_t pairs = InterpolationFilter::numPairs(factor);
            constexpr std::size_t inner_pairs = InterpolationFilter::inner_pairs;
            constexpr std::size_t block_frames = vectors * Ops::width;
            /* The filter must not reach further back than to the previous block */
            constexpr bool can_skip_blocks = block_frames >= InterpolationFilter::history(factor);
            const std::size_t channels = fixed_channels != 0 ? fixed_channels : num_channels;

            const Vector zero = Ops::broadcast(0.f);
            const Vector max_gain = Ops::broadcast(filter.max_gain);
            const Vector half_scale = Ops::broadcast(filter.half_scale);
            const Vector quarter_scale = Ops::broadcast(filter.quarter_scale);

            Vector samples[max_channels];  /* Maximum of all samples so far */
            Vector level[max_channels];    /* What has to be exceeded to matter. Equal for all lanes of a channel. */
            Vector current[max_channels];  /* Maximum of the samples in this block */
            Vector previous[max_channels]; /* Maximum of the samples in the previous block */
            float initial_level[max_channels * Ops::width];
            for (std::size_t i = 0; i < channels * Ops::width; ++i) {
                initial_level[i] = true_peak[i % channels];
            }
            for (std::size_t v = 0; v < channels; ++v) {
                samples[v] = previous[v] = zero;
                level[v] = Ops::load(initial_level + v * Ops::width);
            }

            for (std::size_t start = 0; start < frames; start += block_frames) {
                bool is_candidate = start == 0 || !can_skip_blocks;
                if (start + block_frames > frames) {
                    /* Seeing some of the samples twice does not change the maximum */
                    start = frames - block_frames;
                    is_candidate = true;
                }
                const float* block = src + start * channels;
                /* The history is not included in the level, so nothing can be ruled out where the filter reaches it */
                const bool uses_history = start < InterpolationFilter::history(factor);

                int is_louder = 0;
                int may_be_louder = 0;
                for (std::size_t v = 0; v < channels; ++v) {
                    Vector maximum = zero;
                    for (std::size_t i = 0; i < vectors; ++i) {
                        maximum = Ops::max(Ops::abs(Ops::load(block + (i * channels + v) * Ops::width)), maximum);
                    }
                    const Vector limit = Ops::mul(Ops::max(maximum, previous[v]), max_gain);
                    may_be_louder |= Ops::anyGreater(limit, level[v]);
                    is_louder |= Ops::anyGreater(maximum, level[v]);
                    samples[v] = Ops::max(maximum, samples[v]);
                    current[v] = previous[v] = maximum;
                }
                if (!is_candidate && !may_be_louder) {
                    continue;
                }
                if (is_louder) {
                    for (std::size_t v = 0; v < channels; ++v) {
                        level[v] = Ops::max(current[v], level[v]);
                    }
                    shareMaximum<Ops>(level, channels, true_peak);
                }

                is_louder = 0;
                for (std::size_t v = 0; v < channels; ++v) {
                    Vector maximum = level[v];
                    for (std::size_t i = 0; i < vectors; ++i) {
                        const float* newest = block + (i * channels + v) * Ops::width;
                        InterpolationSums<Ops> inner{zero, zero, zero};
                        addTapPairs<Ops, factor, 0, inner_pairs>(filter, newest, channels, inner);
                        /* No sample is above the level, which limits what the outer pairs can contribute */
                        Vector limit = Ops::mul(Ops::abs(inner.half), half_scale);
                        if constexpr (factor == 4) {
                            const Vector quarters =
                                Ops::add(Ops::abs(inner.quarter_sum), Ops::abs(inner.quarter_difference));
                            limit = Ops::max(Ops::mul(quarters, quarter_scale), limit);
                        }
                        if (!uses_history && !Ops::anyGreater(limit, level[v])) {
                            continue;
                        }
                        InterpolationSums<Ops> outer{zero, zero, zero};
                        addTapPairs<Ops, factor, inner_pairs, pairs>(filter, newest, channels, outer);
                        maximum = Ops::max(Ops::abs(Ops::add(outer.half, inner.half)), maximum);
                        if constexpr (factor == 4) {
                            /* max(|a + b|, |a - b|) = |a| + |b| */
                            const Vector quarters =
                                Ops::add(Ops::abs(Ops::add(outer.quarter_sum, inner.quarter_sum)),
                                         Ops::abs(Ops::add(outer.quarter_difference, inner.quarter_difference)));
                            maximum = Ops::max(quarters, maximum);
                        }
                    }
                    is_louder |= Ops::anyGreater(maximum, level[v]);
                    current[v] = maximum;
                }
                if (is_louder) {
                    for (std::size_t v = 0; v < channels; ++v) {
                        level[v] = current[v];
                    }
                    shareMaximum<Ops>(level, channels, true_peak);
                }
            }
            shareMaximum<Ops>(samples, channels, sample_peak);
        }

        /** @brief Find sample peaks in interleaved audio. Similar to peakKernel, but without any interpolation. */
        template <class Ops, std::size_t vectors>
        void samplePeakKernel(const float* src, std::size_t channels, std::size_t frames, float* sample_peak)
        {
            using Vector = typename Ops::Vector;
            constexpr std::size_t block_frames = vectors * Ops::width;
            Vector samples[max_channels];
            for (std::size_t v = 0; v < channels; ++v) {
                samples[v] = Ops::broadcast(0.f);
            }
            for (std::size_t start = 0; start < frames; start += block_frames) {
                if (start + block_frames > frames) {
                    start = frames - block_frames;
                }
                for (std::size_t v = 0; v < channels; ++v) {
                    Vector maximum = samples[v];
                    for (std::size_t i = 0; i < vectors; ++i) {
                        const float* position = src + start * channels + (i * channels + v) * Ops::width;
                        maximum = Ops::max(Ops::abs(Ops::load(position)), maximum);
                    }
                    samples[v] = maximum;
                }
            }
            shareMaximum<Ops>(samples, channels, sample_peak);
        }

        /** @brief Choose the kernel for the given number of channels and oversampling factor */
        template <class Ops, std::size_t vectors>
        void findPeaksWith(const InterpolationFilter& filter, const float* src, std::size_t channels,
                           std::size_t frames, float* sample_peak, float* true_peak)
        {
            if (filter.factor == 4) {
                switch (channels) {
                case 1: return peakKernel<Ops, 4, 1, vectors>(filter, src, channels, frames, sample_peak, true_peak);
                case 2: return peakKernel<Ops, 4, 2, vectors>(filter, src, channels, frames, sample_peak, true_peak);
                default: return peakKernel<Ops, 4, 0, vectors>(filter, src, channels, frames, sample_peak, true_peak);
                }
            }
            switch (channels) {
            case 1: return peakKernel<Ops, 2, 1, vectors>(filter, src, channels, frames, sample_peak, true_peak);
            case 2: return peakKernel<Ops, 2, 2, vectors>(filter, src, channels, frames, sample_peak, true_peak);
            default: return peakKernel<Ops, 2, 0, vectors>(filter, src, channels, frames, sample_peak, true_peak);
            }
        }
    }  // namespace
}  // namespace loudness::detail
#endif  // LIBLOUDNESS_INTERPOLATOR_KERNEL_HPP
