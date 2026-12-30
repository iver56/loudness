/* See LICENSE file for copyright and license details. */

#ifndef LIBLOUDNESS_KFILTER_HPP
#define LIBLOUDNESS_KFILTER_HPP

#include <cstddef>
#include <vector>

namespace loudness {
    /**
     * @brief BS.1770 K-weighting: a shelving filter followed by a high-pass filter
     *
     * The shelving filter is a direct form 2 biquad, normalized so that its first numerator coefficient is 1.
     *
     * The high-pass filter 1 / (1 + a1 z^-1 + a2 z^-2) * (1 - z^-1)^2 has its poles very close to z = 1, so its direct
     * form state gets large, and precision is lost when the numerator cancels it out again. Therefore, the state is the
     * latest difference d[n] = w[n] - w[n-1] and the sum w[n-1] instead. With c = 1 + a1 + a2, that gives
     *     d[n] = u[n] - c w[n-2] + (a2 - c) d[n-1],    y[n] = d[n] - d[n-1]
     * Expressing d[n] by w[n-2], and not w[n-1], shortens the chain of dependent operations between samples, which is
     * what limits the speed.
     */
    class KFilter {
    public:
        /** Number of independent signals filtered at the same time by filterLanes */
        static constexpr std::size_t num_lanes = 4;

        struct Coefficients {
            /** Applied to the squares of the filtered samples, which is cheaper than applying a gain to all samples */
            double energy_gain;
            double shelf_a1;
            double shelf_a2;
            double shelf_b1;
            double shelf_b2;
            double highpass_c;
            double highpass_d;
        };

        template <std::size_t N>
        struct State {
            double shelf1[N];
            double shelf2[N];
            double sum[N];
            double difference[N];
        };
        using LaneState = State<num_lanes>;

        KFilter(double samplerate, unsigned int channels);

        /**
         * @brief Filter consecutive audio of one channel
         * @param src     First sample of the channel
         * @param stride  Distance between consecutive samples of the channel
         * @param squared Output, the squares of the filtered samples
         */
        template <typename T>
        void filter(const T* src, std::size_t stride, std::size_t frames, std::size_t channel, double* squared);

        /**
         * @brief Filter num_lanes independent signals at the same time
         * @param src     First sample of each lane
         * @param stride  Distance between consecutive samples of a lane
         * @param energy  The sum of the squares of the filtered samples is added to this, one per lane
         * @param squared Output, the squares of the filtered samples, with interleaved lanes. Skipped if nullptr.
         */
        template <typename T>
        void filterLanes(LaneState& state, const T* const* src, std::size_t stride, std::size_t frames, double* energy,
                         double* squared) const;

        /** @brief State where the first lane continues where the channel left off, and the others start with silence */
        [[nodiscard]] LaneState laneState(std::size_t channel) const;

        /** @brief Let the channel continue where the last lane left off */
        void continueFromLastLane(std::size_t channel, const LaneState& state);

        /**
         * @brief manually flush floats to zero for channel
         * @warning Use architecture FTZ if available for better optimization
         * @param channel
         */
        void manuallyFTZ(std::size_t channel);

    private:
        Coefficients coefficients_;
        /** one state per channel. */
        std::vector<State<1>> state_;
    };
}  // namespace loudness
#endif  // LIBLOUDNESS_KFILTER_HPP
