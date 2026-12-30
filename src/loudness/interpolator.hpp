/* See LICENSE file for copyright and license details. */

#ifndef LIBLOUDNESS_INTERPOLATOR_HPP
#define LIBLOUDNESS_INTERPOLATOR_HPP

#include <cstddef>
#include <vector>

namespace loudness {
    /**
     * @brief Hann-windowed sinc with 49 taps, for oversampling by a factor of 2 or 4
     *
     * The filter is symmetric. Coefficients are stored per pair of taps, starting with the pair in the middle. Let a be
     * the sum of the two samples of a pair, the later one plus the earlier one, and b the difference.
     *
     * The value half way between two samples is the sum of half * a. When oversampling by 4, there are also values at
     * 1/4 and 3/4. Their coefficients are the same, but in reverse order. So with
     *     A = sum of quarter_sum * a,    B = sum of quarter_difference * b
     * those two values are A + B and A - B.
     */
    struct InterpolationFilter {
        static constexpr unsigned int taps = 49;
        /** The number of pairs to look at before deciding if the others are needed as well */
        static constexpr std::size_t inner_pairs = 2;

        static constexpr std::size_t numPairs(unsigned int factor) { return (taps - 1) / factor / 2; }
        /** The number of frames needed in addition to the current one */
        static constexpr std::size_t history(unsigned int factor) { return 2 * numPairs(factor) - 1; }

        explicit InterpolationFilter(unsigned int factor);

        unsigned int factor;
        /* The number of pairs is (taps - 1) / factor / 2. There are only quarters if the factor is 4. */
        float half[(taps - 1) / 2 / 2];
        float quarter_sum[(taps - 1) / 4 / 2];
        float quarter_difference[(taps - 1) / 4 / 2];

        /** No interpolated value can be larger than the largest sample times this */
        float max_gain;
        /** If no sample is above a level, and the contribution of the inner pairs times this is not above that level
         * either, then the interpolated value is not above that level. */
        float half_scale;
        float quarter_scale;
    };

    /**
     * @brief Finds the peaks of the samples and the interpolated values between them
     */
    class Interpolator {
    public:
        /** @param factor 2 or 4 */
        Interpolator(unsigned int factor, unsigned int channels);

        /** @brief Process all channels of interleaved audio */
        template <typename T>
        void process(const T* src, std::size_t frames);
        /** @brief Process one channel. Different channels can be processed at the same time by different threads. */
        template <typename T>
        void processChannel(const T* src, std::size_t frames, std::size_t channel);

        /** @brief True peak of the audio that was processed most recently. Also takes the samples into account. */
        [[nodiscard]] double peak(std::size_t channel) const;
        /** @brief The largest true peak of all channels */
        [[nodiscard]] double peak() const;
        /** @brief Sample peak of the audio that was processed most recently, with the precision of float */
        [[nodiscard]] double samplePeak(std::size_t channel) const;

    private:
        template <typename T>
        void process(const T* src, std::size_t frames, std::size_t first_channel, std::size_t channels);
        /** @brief Raise the peaks to those of the given audio if they are higher, and update the history */
        void addPeaks(const float* src, std::size_t frames, std::size_t first_channel, std::size_t channels);

        const InterpolationFilter filter_;
        const std::size_t history_frames_;
        /** The most recent frames of previously processed audio. One channel after the other. */
        std::vector<float> history_;
        std::vector<float> sample_peak_;
        std::vector<float> true_peak_;
    };

    /** @brief Find the sample peak of each channel of interleaved audio, without any interpolation */
    void findSamplePeaks(const float* src, std::size_t frames, std::size_t channels, float* sample_peak);
}  // namespace loudness
#endif  // LIBLOUDNESS_INTERPOLATOR_HPP
