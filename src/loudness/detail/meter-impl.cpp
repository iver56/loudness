/* See LICENSE file for copyright and license details. */

#include "meter-impl.hpp"

#include <BS_thread_pool_light.hpp>
#include <algorithm>
#include <array>
#include <cassert>
#include <deque>
#include <gcem.hpp>
#include <limits>
#include <numeric>
#include <optional>
#include <type_traits>
#include <vector>

#include "loudness/bs1770-calculator.hpp"
#include "loudness/constants.hpp"
#include "loudness/interpolator.hpp"
#include "loudness/k-filter.hpp"
#include "loudness/utils.hpp"

namespace loudness::detail {
    struct Impl {
        Impl(unsigned int channels, unsigned long samplerate, Mode mode);

        /** Number of subblocks to store. Each subblock is 100ms*/
        static constexpr int num_subblocks = st_subblocks;

        void initChannelMap(std::size_t num_channels);
        void initAudioBuffers(unsigned num_channels, unsigned long samplerate);
        void initInterpolator(unsigned num_channels, unsigned long samplerate);
        void recalcChannelWeights();
        void calcSubBlocks();
        void addSubBlock(double energy);
        void addGatingBlocks();
        void addIntegrationBlock();
        void addShorttermBlock();
        [[nodiscard]] double energyInInterval(std::size_t interval_frames) const;

        void addFramesLoudness(DataType src, std::size_t frames);

        template <ConstData T>
        void filter(T* src, std::size_t offset, std::size_t frames);

        template <ConstData T>
        std::size_t filterSubBlocksInLanes(T* src, std::size_t offset, std::size_t frames);

        void findPeaks(DataType src, std::size_t frames);

        template <ConstData T>
        void findChannelPeaks(T* const* src, std::size_t frames, std::size_t chan);

        template <typename T>
        void findInterleavedPeaks(const T* src, std::size_t frames);

        void updateSamplePeak(std::size_t chan, double peak);
        void updateTruePeak(std::size_t chan);

        /** Filtered audio data (used as ring buffer). */
        std::vector<std::vector<double>> audio_data_;
        /** Size of audio_data array. */
        std::size_t audio_data_frames_;
        /** Current index for audio_data. */
        std::size_t audio_data_index_ = 0;

        /** Data for subblocks for gating blocks */
        std::size_t calc_audio_index_ = 0;
        std::deque<double> calculated_subblocks_;

        /** The channel map. Has as many elements as there are channels. */
        std::vector<Channel> channel_map_;
        std::vector<double> channel_weight_;

        /** How many samples fit in 100ms (rounded). */
        unsigned long samples_in_100ms_;
        /** How many frames are needed for a gating block. Will correspond to 400ms
         *  of audio at initialization, and 100ms after the first block (75% overlap
         *  as specified in ITU-BS.1770). */
        unsigned long needed_frames_;
        KFilter k_filter_;

        /** Maximum sample peak, one per channel */
        std::vector<double> sample_peak_;
        std::vector<double> last_sample_peak_;
        /** Maximum true peak, one per channel */
        std::vector<double> true_peak_;
        /** The maximum window duration in ms. */
        unsigned long window_ms_;

        std::optional<Interpolator> interpolator_;
        std::unique_ptr<BS1770Calculator> bs1770_calculator_;

        std::optional<BS::thread_pool_light> pool_;
        Mode mode_;
    };

    Impl::Impl(unsigned int channels, unsigned long samplerate, Mode mode)
        : samples_in_100ms_(roundedDivide<subblocks_in_s>(samplerate)),
          /* the first block needs 400ms of audio data */
          needed_frames_(samples_in_100ms_ * m_subblocks),
          k_filter_(static_cast<double>(samplerate), channels),
          sample_peak_(channels),
          last_sample_peak_(channels),
          true_peak_(channels),
          mode_(mode)
    {
        initChannelMap(channels);

        if ((mode & Mode::Histogram) == Mode::Histogram) {
            bs1770_calculator_ = std::make_unique<HistogramCalculator>();
        }
        else {
            bs1770_calculator_ = std::make_unique<BlockListCalculator>();
        }

        if ((mode & Mode::EBU_S) == Mode::EBU_S) {
            window_ms_ = shortterm_block_ms;
        }
        else if ((mode & Mode::EBU_M) == Mode::EBU_M) {
            window_ms_ = momentary_block_ms;
        }
        else {
            // Disable window
            window_ms_ = 0;
        }

        initAudioBuffers(channels, samplerate);

        if ((mode & Mode::TruePeak) == Mode::TruePeak) {
            initInterpolator(channels, samplerate);
        }
    }

    void Impl::initChannelMap(std::size_t num_channels)
    {
        channel_map_.resize(num_channels);
        if (num_channels == 4) {
            channel_map_[0] = Channel::Left;
            channel_map_[1] = Channel::Right;
            channel_map_[2] = Channel::LeftSurround;
            channel_map_[3] = Channel::RightSurround;
        }
        else if (num_channels == 5) {
            channel_map_[0] = Channel::Left;
            channel_map_[1] = Channel::Right;
            channel_map_[2] = Channel::Center;
            channel_map_[3] = Channel::LeftSurround;
            channel_map_[4] = Channel::RightSurround;
        }
        else {
            for (std::size_t i = 0; i < num_channels; ++i) {
                switch (i) {
                case 0:
                    channel_map_[i] = Channel::Left;
                    break;
                case 1:
                    channel_map_[i] = Channel::Right;
                    break;
                case 2:
                    channel_map_[i] = Channel::Center;
                    break;
                case 3:
                    channel_map_[i] = Channel::Unused;
                    break;
                case 4:
                    channel_map_[i] = Channel::LeftSurround;
                    break;
                case 5:
                    channel_map_[i] = Channel::RightSurround;
                    break;
                default:
                    channel_map_[i] = Channel::Unused;
                    break;
                }
            }
        }
        recalcChannelWeights();
    }

    void Impl::recalcChannelWeights()
    {
        channel_weight_.clear();
        for (const auto& channel : channel_map_) {
            switch (channel) {
            case Channel::Mp110: case Channel::Mm110: case Channel::Mp060: case Channel::Mm060: case Channel::Mp090: case Channel::Mm090:
                channel_weight_.push_back(1.41);
                break;
            case Channel::DualMono:
                channel_weight_.push_back(2.0);
                break;
            case Channel::Unused:
                channel_weight_.push_back(0.0);
                break;
            [[likely]] default:
                channel_weight_.push_back(1.0);
            }
        }
    }

    void Impl::initAudioBuffers(unsigned num_channels, unsigned long samplerate)
    {
        audio_data_frames_ = (samplerate * window_ms_) / milliseconds_in_second;
        if (audio_data_frames_ % samples_in_100ms_ != 0) {
            /* round up to multiple of samples_in_100ms */
            audio_data_frames_ = (audio_data_frames_ + samples_in_100ms_) - (audio_data_frames_ % samples_in_100ms_);
        }
        audio_data_.assign(num_channels, std::vector<double>(audio_data_frames_));

        /* the first block needs 400ms of audio data */
        needed_frames_ = samples_in_100ms_ * m_subblocks;
        /* start at the beginning of the buffer */
        audio_data_index_ = 0;
        calc_audio_index_ = 0;
    }

    void Impl::initInterpolator(unsigned int num_channels, unsigned long samplerate)
    {
        if (samplerate < 96000) {
            interpolator_.emplace(4, num_channels);
        }
        else if (samplerate < 192000) {
            interpolator_.emplace(2, num_channels);
        }
        else {
            interpolator_ = std::nullopt;
        }
    }

    /** Pointer to a sample in either interleaved or planar audio */
    template <ConstData T>
    auto samplePointer(T* src, std::size_t frame, std::size_t channel, std::size_t channels)
    {
        if constexpr (std::is_pointer_v<T>) {
            return src[channel] + frame;
        }
        else {
            return src + frame * channels + channel;
        }
    }

    template <ConstData T>
    void Impl::filter(T* src, std::size_t offset, std::size_t frames)
    {
        // Apply filter
        const std::size_t channels = audio_data_.size();
        const std::size_t stride = std::is_pointer_v<T> ? 1 : channels;
        for (std::size_t c = 0; c < channels; ++c) {
            if (channel_map_[c] == Channel::Unused) {
                continue;
            }
            k_filter_.filter(samplePointer(src, offset, c, channels), stride, frames, c,
                             audio_data_[c].data() + audio_data_index_);
#ifdef MANUALLY_FTZ
            k_filter_.manuallyFTZ(c);
#endif
        }
        audio_data_index_ += frames;
    }

    /**
     * @brief Filter as many whole subblocks as possible, and add the resulting gating blocks
     *
     * In the filter, every sample depends on the previous one, so SIMD does not help with one stretch of audio.
     * Instead, divide the audio into one segment per lane, and filter all segments at the same time.
     *
     * All lanes but the first start with an empty filter state, some time before the audio they are responsible for.
     * The error this causes decays by exp(-239 t), where t is the time in seconds, because of the poles of the
     * high-pass filter in KFilter. After 200 ms, it is down by a factor of about 1e-19, far below the precision of
     * double.
     *
     * @return The number of frames that were processed. Zero if the audio is not suitable.
     */
    template <ConstData T>
    std::size_t Impl::filterSubBlocksInLanes(T* src, std::size_t offset, std::size_t frames)
    {
        constexpr std::size_t lanes = KFilter::num_lanes;
        constexpr std::size_t warmup = 2;
        static_assert(warmup * subblock_ms >= 200);
        /* Small enough to keep the audio of all lanes in the L1 cache while looping over a few channels */
        constexpr std::size_t max_chunk_frames = 480;
        /* 200 dB above full scale. If the audio is louder than this, the ringing of the filter may still matter after the
         * warmup. NaN and infinity never leave the filter. In those cases, leave all of the audio to the regular filter.
         * It overwrites what has been written to the audio buffer here. */
        const double max_energy = 1e20 * static_cast<double>(samples_in_100ms_);

        const std::size_t subblocks = frames / samples_in_100ms_;
        if (subblocks < m_subblocks) {
            return 0;
        }

        /* All lanes filter the same number of subblocks, so what they are responsible for may overlap a bit */
        const std::size_t subblocks_per_lane = warmup + (subblocks - warmup + lanes - 1) / lanes;
        std::array<std::size_t, lanes> first_subblock;
        for (std::size_t l = 0; l < lanes; ++l) {
            first_subblock[l] = l * (subblocks - subblocks_per_lane) / (lanes - 1);
        }

        const std::size_t channels = audio_data_.size();
        const std::size_t stride = std::is_pointer_v<T> ? 1 : channels;
        const std::size_t buffer_subblocks = audio_data_frames_ / samples_in_100ms_;
        const std::size_t buffer_position = audio_data_index_ / samples_in_100ms_;

        std::vector<KFilter::LaneState> states;
        states.reserve(channels);
        for (std::size_t c = 0; c < channels; ++c) {
            states.push_back(k_filter_.laneState(c));
        }
        std::vector<double> subblock_energies(subblocks);
        std::array<double, lanes * max_chunk_frames> squared;

        for (std::size_t s = 0; s < subblocks_per_lane; ++s) {
            const auto is_warm = [s](std::size_t lane) { return lane == 0 || s >= warmup; };
            /* Only the most recent subblocks have to end up in the audio buffer */
            const auto is_buffered = [&](std::size_t lane) {
                return is_warm(lane) && first_subblock[lane] + s + buffer_subblocks >= subblocks;
            };
            bool any_buffered = false;
            for (std::size_t l = 0; l < lanes; ++l) {
                any_buffered |= is_buffered(l);
            }

            std::array<double, lanes> energy{};
            for (std::size_t start = 0; start < samples_in_100ms_; start += max_chunk_frames) {
                const std::size_t chunk_frames = std::min<std::size_t>(max_chunk_frames, samples_in_100ms_ - start);
                for (std::size_t c = 0; c < channels; ++c) {
                    if (channel_map_[c] == Channel::Unused) {
                        continue;
                    }
                    std::array<decltype(samplePointer(src, 0, 0, 0)), lanes> lane_src;
                    for (std::size_t l = 0; l < lanes; ++l) {
                        const std::size_t frame = offset + (first_subblock[l] + s) * samples_in_100ms_ + start;
                        lane_src[l] = samplePointer(src, frame, c, channels);
                    }
                    std::array<double, lanes> channel_energy{};
                    k_filter_.filterLanes(states[c], lane_src.data(), stride, chunk_frames, channel_energy.data(),
                                          any_buffered ? squared.data() : nullptr);
                    for (std::size_t l = 0; l < lanes; ++l) {
                        energy[l] += channel_weight_[c] * channel_energy[l];
                        if (is_buffered(l)) {
                            const std::size_t buffer_subblock =
                                (buffer_position + first_subblock[l] + s) % buffer_subblocks;
                            double* audio = audio_data_[c].data() + buffer_subblock * samples_in_100ms_ + start;
                            for (std::size_t i = 0; i < chunk_frames; ++i) {
                                audio[i] = squared[i * lanes + l];
                            }
                        }
                    }
                }
            }
            for (std::size_t l = 0; l < lanes; ++l) {
                /* Written like this to also catch NaN */
                if (!(energy[l] <= max_energy)) {
                    return 0;
                }
                if (is_warm(l)) {
                    subblock_energies[first_subblock[l] + s] = energy[l];
                }
            }
        }

        for (std::size_t c = 0; c < channels; ++c) {
            if (channel_map_[c] != Channel::Unused) {
                k_filter_.continueFromLastLane(c, states[c]);
            }
        }
        /* The first gating block needs several subblocks, all other blocks only need one more */
        const std::size_t needed_subblocks = needed_frames_ / samples_in_100ms_;
        for (std::size_t i = 0; i < subblocks; ++i) {
            addSubBlock(subblock_energies[i]);
            if (i + 1 >= needed_subblocks) {
                addGatingBlocks();
            }
        }
        needed_frames_ = samples_in_100ms_;
        audio_data_index_ = (buffer_position + subblocks) % buffer_subblocks * samples_in_100ms_;
        calc_audio_index_ = audio_data_index_;

        return subblocks * samples_in_100ms_;
    }

    /** Whether float can represent all values of T, apart from the scaling of integers */
    template <typename T>
    constexpr bool fits_in_float = std::numeric_limits<T>::digits <= std::numeric_limits<float>::digits;

    void Impl::updateSamplePeak(std::size_t chan, double peak)
    {
        last_sample_peak_[chan] = peak;
        sample_peak_[chan] = std::max(sample_peak_[chan], peak);
    }

    void Impl::updateTruePeak(std::size_t chan)
    {
        true_peak_[chan] = std::max(true_peak_[chan], interpolator_->peak(chan));
    }

    template <ConstData T>
    void Impl::findChannelPeaks(T* const* src, std::size_t frames, std::size_t chan)
    {
        using Sample = std::remove_const_t<T>;
        if (interpolator_.has_value()) {
            interpolator_->processChannel(src[chan], frames, chan);
            updateTruePeak(chan);
            if constexpr (fits_in_float<Sample>) {
                updateSamplePeak(chan, interpolator_->samplePeak(chan));
                return;
            }
        }
        if constexpr (std::is_same_v<Sample, float>) {
            float peak = 0.f;
            loudness::findSamplePeaks(src[chan], frames, 1, &peak);
            updateSamplePeak(chan, peak);
        }
        else {
            const auto [min, max] = std::minmax_element(src[chan], src[chan] + frames);
            updateSamplePeak(chan, frames == 0 ? 0.0
                                               : std::max(-static_cast<double>(*min), static_cast<double>(*max)) /
                                                     getScalingFactor<Sample>());
        }
    }

    template <typename T>
    void Impl::findInterleavedPeaks(const T* src, std::size_t frames)
    {
        const std::size_t channels = sample_peak_.size();
        if (interpolator_.has_value()) {
            interpolator_->process(src, frames);
            for (std::size_t c = 0; c < channels; ++c) {
                updateTruePeak(c);
                if constexpr (fits_in_float<T>) {
                    updateSamplePeak(c, interpolator_->samplePeak(c));
                }
            }
            if constexpr (fits_in_float<T>) {
                return;
            }
        }
        if constexpr (std::is_same_v<T, float>) {
            std::array<float, max_channels> peaks;
            loudness::findSamplePeaks(src, frames, channels, peaks.data());
            for (std::size_t c = 0; c < channels; ++c) {
                updateSamplePeak(c, peaks[c]);
            }
        }
        else {
            for (std::size_t c = 0; c < channels; ++c) {
                double max = 0.0;
                for (std::size_t i = 0; i < frames; ++i) {
                    max = std::max(max, std::abs(static_cast<double>(src[i * channels + c])));
                }
                updateSamplePeak(c, max / getScalingFactor<T>());
            }
        }
    }

    void Impl::findPeaks(DataType src, std::size_t frames)
    {
        std::visit(
            [this, frames](auto src) {
                if constexpr (std::is_pointer_v<std::remove_pointer_t<decltype(src)>>) {
                    for (std::size_t c = 0; c < sample_peak_.size(); ++c) {
                        findChannelPeaks(src, frames, c);
                    }
                }
                else {
                    findInterleavedPeaks(src, frames);
                }
            },
            src);
    }

    double Impl::energyInInterval(std::size_t interval_frames) const
    {
        double sum = 0.0;
        for (std::size_t c = 0; c < channel_map_.size(); ++c) {
            if (channel_map_[c] == Channel::Unused) {
                continue;
            }
            double channel_sum = 0.0;
            if (audio_data_index_ < interval_frames) {
                // Read over the seam in the circular buffer
                channel_sum += std::reduce(audio_data_[c].cbegin(), audio_data_[c].cbegin() + audio_data_index_, 0.0) +
                               std::reduce(audio_data_[c].crbegin(),
                                           audio_data_[c].crbegin() + interval_frames - audio_data_index_, 0.0);
            }
            else {
                channel_sum += std::reduce(audio_data_[c].cbegin() + audio_data_index_ - interval_frames,
                                           audio_data_[c].cbegin() + audio_data_index_, 0.0);
            }
            channel_sum *= channel_weight_[c];

            sum += channel_sum;
        }

        return sum / static_cast<double>(interval_frames);
    }

    void Impl::addFramesLoudness(DataType src, std::size_t frames)
    {
        const ScopedFTZ guard;
        std::size_t src_index = 0;
        /* Without gating blocks, only the audio buffer is needed */
        bool try_lanes = (mode_ & Mode::EBU_I) == Mode::EBU_I || (mode_ & Mode::EBU_LRA) == Mode::EBU_LRA;
        while (frames > 0) {
            if (try_lanes && audio_data_index_ == calc_audio_index_) {
                const std::size_t processed_frames = std::visit(
                    [this, src_index, frames](auto&& src) { return filterSubBlocksInLanes(src, src_index, frames); },
                    src);
                src_index += processed_frames;
                frames -= processed_frames;
                /* Whatever is left is either too short or not suitable */
                try_lanes = false;
            }
            else if (frames >= needed_frames_) {
                std::visit([this, src_index](auto&& src) { filter(src, src_index, needed_frames_); }, src);
                src_index += needed_frames_;
                frames -= needed_frames_;
                /* calculate the new gating block */
                if ((mode_ & Mode::EBU_I) == Mode::EBU_I || (mode_ & Mode::EBU_LRA) == Mode::EBU_LRA) {
                    calcSubBlocks();
                    addGatingBlocks();
                }
                /* 100ms are needed for all blocks besides the first one */
                needed_frames_ = samples_in_100ms_;
                /* reset audio_data_index when buffer full */
                if (audio_data_index_ == audio_data_frames_) {
                    audio_data_index_ = 0;
                }
                if (calc_audio_index_ == audio_data_frames_) {
                    calc_audio_index_ = 0;
                }
            }
            else {
                std::visit([this, src_index, frames](auto&& src) { filter(src, src_index, frames); }, src);
                needed_frames_ -= static_cast<unsigned long>(frames);
                frames = 0;
            }
        }
    }

    void Impl::calcSubBlocks()
    {
        for (; calc_audio_index_ + samples_in_100ms_ <= audio_data_index_; calc_audio_index_ += samples_in_100ms_) {
            double sum = 0.0;
            for (std::size_t c = 0; c < channel_map_.size(); ++c) {
                if (channel_map_[c] == Channel::Unused) {
                    continue;
                }
                sum += channel_weight_[c] * std::reduce(audio_data_[c].cbegin() + calc_audio_index_,
                                                        audio_data_[c].cbegin() + calc_audio_index_ + samples_in_100ms_,
                                                        0.0);
            }
            addSubBlock(sum);
        }
    }

    void Impl::addSubBlock(double energy)
    {
        calculated_subblocks_.push_back(energy);
        if (calculated_subblocks_.size() > num_subblocks) [[likely]] {
            calculated_subblocks_.pop_front();
        }
    }

    void Impl::addGatingBlocks()
    {
        if ((mode_ & Mode::EBU_I) == Mode::EBU_I) {
            addIntegrationBlock();
        }
        if ((mode_ & Mode::EBU_LRA) == Mode::EBU_LRA && calculated_subblocks_.size() >= st_subblocks) {
            addShorttermBlock();
        }
    }

    void Impl::addIntegrationBlock()
    {
        double sum = std::reduce(calculated_subblocks_.crbegin(), calculated_subblocks_.crbegin() + m_subblocks, 0.0);
        sum /= static_cast<double>(m_subblocks * samples_in_100ms_);
        if (sum >= absolute_gate) [[likely]] {
            bs1770_calculator_->addBlock(sum);
        }
    }

    void Impl::addShorttermBlock()
    {
        double sum = std::reduce(calculated_subblocks_.crbegin(), calculated_subblocks_.crbegin() + st_subblocks, 0.0);
        sum /= static_cast<double>(st_subblocks * samples_in_100ms_);
        if (sum >= absolute_gate) [[likely]] {
            bs1770_calculator_->addShortTermBlock(sum);
        }
    }

    /* Meter */

    Meter::Meter(NumChannels channels, Samplerate samplerate, Mode mode)
        : mode_(mode),
          channels_(channels.get()),
          samplerate_(samplerate.get()),
          pimpl_(std::make_unique<Impl>(channels_, samplerate_, mode))
    {
    }

    Meter::~Meter() noexcept = default;
    Meter::Meter(Meter&& other) noexcept = default;
    Meter& Meter::operator=(Meter&& other) noexcept = default;

    void Meter::reset() { pimpl_ = std::make_unique<Impl>(channels_, samplerate_, mode_); }

    void Meter::setChannel(unsigned int channel_index, Channel value)
    {
        if (channel_index >= channels_) {
            throw std::out_of_range("Invalid channel index");
        }
        if (pimpl_->channel_map_[channel_index] != value) {
            pimpl_->channel_map_[channel_index] = value;
            pimpl_->recalcChannelWeights();
        }
    }

    bool Meter::changeParameters(NumChannels channels, Samplerate samplerate)
    {
        if (channels_ == channels.get() && samplerate_ == samplerate.get()) {
            return false;
        }

        if (channels.get() != channels_) {
            channels_ = channels.get();
            pimpl_->sample_peak_.assign(channels_, 0.0);
            pimpl_->last_sample_peak_.assign(channels_, 0.0);
            pimpl_->true_peak_.assign(channels_, 0.0);

            pimpl_->initChannelMap(channels_);
        }
        if (samplerate.get() != samplerate_) {
            samplerate_ = samplerate.get();
            pimpl_->samples_in_100ms_ = roundedDivide<subblocks_in_s>(samplerate_);
        }

        /* If we're here, either samplerate or channels
         * have changed. Re-init filter. */
        pimpl_->k_filter_ = KFilter(static_cast<double>(samplerate_), channels_);

        pimpl_->initAudioBuffers(channels_, samplerate_);

        if ((mode_ & Mode::TruePeak) == Mode::TruePeak) {
            pimpl_->initInterpolator(channels_, samplerate_);
        }

        return true;
    }

    bool Meter::setMaxWindow(unsigned long window_ms)
    {
        if (window_ms > max_window_ms) {
            throw std::domain_error("Requested window too large");
        }
        if ((mode_ & Mode::EBU_S) == Mode::EBU_S && window_ms < shortterm_block_ms) {
            window_ms = shortterm_block_ms;
        }
        else if ((mode_ & Mode::EBU_M) == Mode::EBU_M && window_ms < momentary_block_ms) {
            window_ms = momentary_block_ms;
        }

        if (window_ms == pimpl_->window_ms_) {
            return false;
        }

        pimpl_->window_ms_ = window_ms;
        pimpl_->initAudioBuffers(channels_, samplerate_);
        return true;
    }

    bool Meter::setMaxHistory(unsigned long history_ms)
    {
        if ((mode_ & Mode::EBU_LRA) == Mode::EBU_LRA && history_ms < shortterm_block_ms) {
            history_ms = shortterm_block_ms;
        }
        else if ((mode_ & Mode::EBU_M) == Mode::EBU_M && history_ms < momentary_block_ms) {
            history_ms = momentary_block_ms;
        }

        return pimpl_->bs1770_calculator_->setMaxHistory(history_ms);
    }

    void Meter::addFramesMT(DataType src, std::size_t frames)
    {
        /* Lazely spin up threads when needed. */
        if (not pimpl_->pool_.has_value()) {
            pimpl_->pool_.emplace();
        }

        if ((mode_ & Mode::SamplePeak) == Mode::SamplePeak) {
            /* Interleaved channels are processed together, which is a lot faster than one by one. Sample peaks are so
             * lightweight that it is never worth it to parallelize them. */
            const bool parallelize_channels = std::visit(
                [this](auto src) {
                    return std::is_pointer_v<std::remove_pointer_t<decltype(src)>> && pimpl_->interpolator_.has_value();
                },
                src);
            if (parallelize_channels) {
                for (unsigned int c = 0; c < channels_; ++c) {
                    pimpl_->pool_->push_task([this, c, src, frames] {
                        const ScopedFTZ guard;
                        std::visit(
                            [this, c, frames](auto src) {
                                if constexpr (std::is_pointer_v<std::remove_pointer_t<decltype(src)>>) {
                                    pimpl_->findChannelPeaks(src, frames, c);
                                }
                            },
                            src);
                    });
                }
            }
            else {
                pimpl_->pool_->push_task([this, src, frames] {
                    const ScopedFTZ guard;
                    pimpl_->findPeaks(src, frames);
                });
            }
        }
        if ((mode_ & Mode::EBU_M) == Mode::EBU_M) {
            pimpl_->pool_->push_task(&Impl::addFramesLoudness, pimpl_.get(), src, frames);
        }

        pimpl_->pool_->wait_for_tasks();
    }

    void Meter::addFrames(DataType src, std::size_t frames)
    {
        const ScopedFTZ guard;
        if ((mode_ & Mode::SamplePeak) == Mode::SamplePeak) {
            pimpl_->findPeaks(src, frames);
        }

        if ((mode_ & Mode::EBU_M) == Mode::EBU_M) {
            pimpl_->addFramesLoudness(src, frames);
        }
    }

    double Meter::relativeThreshold() const
    {
        auto [above_thresh_counter, relative_threshold] = pimpl_->bs1770_calculator_->blockCountAndSum();

        if (above_thresh_counter == 0) {
            return absolute_gate_LUFS;
        }

        relative_threshold /= static_cast<double>(above_thresh_counter);
        relative_threshold *= relative_gate_factor;

        return energyToLoudness(relative_threshold);
    }

    double Meter::loudnessGlobal() const
    {
        auto [above_thresh_count, block_sum] = pimpl_->bs1770_calculator_->blockCountAndSum();
        if (above_thresh_count == 0) {
            return -HUGE_VAL;
        }

        block_sum /= static_cast<double>(above_thresh_count);

        auto [above_rel_counter, gated_loudness] =
            pimpl_->bs1770_calculator_->loudness(block_sum * relative_gate_factor);

        return above_rel_counter == 0 ? -HUGE_VAL
                                      : energyToLoudness(gated_loudness / static_cast<double>(above_rel_counter));
    }

    double Meter::loudnessMomentary() const
    {
        const double energy = pimpl_->energyInInterval(pimpl_->samples_in_100ms_ * m_subblocks);
        return energy <= 0.0 ? -HUGE_VAL : energyToLoudness(energy);
    }

    double Meter::loudnessShortterm() const
    {
        const double energy = pimpl_->energyInInterval(pimpl_->samples_in_100ms_ * st_subblocks);
        return energy <= 0.0 ? -HUGE_VAL : energyToLoudness(energy);
    }

    double Meter::loudnessRange() const
    {
        // TODO: Find better solution here, avoiding dynamic cast
        if ((mode_ & Mode::Histogram) == Mode::Histogram) {
            return HistogramCalculator::loudnessRangeMultiple(
                {dynamic_cast<HistogramCalculator*>(pimpl_->bs1770_calculator_.get())});
        }
        else {
            return BlockListCalculator::loudnessRangeMultiple(
                {dynamic_cast<BlockListCalculator*>(pimpl_->bs1770_calculator_.get())});
        }
    }

    double Meter::loudnessWindow(unsigned long window_ms) const
    {
        const std::size_t interval_frames = (samplerate_ * window_ms) / milliseconds_in_second;

        if (interval_frames > pimpl_->audio_data_frames_) {
            throw std::domain_error("Requested window larger than currently configured max window");
        }

        const double energy = pimpl_->energyInInterval(interval_frames);
        return energy <= 0.0 ? -HUGE_VAL : energyToLoudness(energy);
    }

    double Meter::loudnessGlobalUngated() const
    {
        auto [above_thresh_count, block_sum] = pimpl_->bs1770_calculator_->blockCountAndSum();
        if (above_thresh_count == 0) {
            return -HUGE_VAL;
        }

        return energyToLoudness(block_sum / static_cast<double>(above_thresh_count));
    }

    double Meter::loudnessGlobalMedian() const
    {
        auto relative_threshold = pimpl_->bs1770_calculator_->ungatedMedianLoudness();
        if (relative_threshold == -HUGE_VAL) {
            return -HUGE_VAL;
        }
        relative_threshold *= relative_gate_factor;

        return energyToLoudness(pimpl_->bs1770_calculator_->medianLoudness(relative_threshold));
    }

    double Meter::loudnessGlobalMedianAfterGate() const
    {
        auto [above_thresh_count, relative_threshold] = pimpl_->bs1770_calculator_->blockCountAndSum();
        if (above_thresh_count == 0) {
            return -HUGE_VAL;
        }
        relative_threshold /= static_cast<double>(above_thresh_count);
        relative_threshold *= relative_gate_factor;

        return energyToLoudness(pimpl_->bs1770_calculator_->medianLoudness(relative_threshold));
    }

    double Meter::loudnessGlobalMedianUngated() const
    {
        return energyToLoudness(pimpl_->bs1770_calculator_->ungatedMedianLoudness());
    }

    double Meter::samplePeak(unsigned int channel_index) const
    {
        if (channel_index >= channels_) {
            throw std::out_of_range("Invalid channel index");
        }

        return pimpl_->sample_peak_[channel_index];
    }

    double Meter::lastSamplePeak(unsigned int channel_index) const
    {
        if (channel_index >= channels_) {
            throw std::out_of_range("Invalid channel index");
        }

        return pimpl_->last_sample_peak_[channel_index];
    }

    double Meter::truePeak(unsigned int channel_index) const
    {
        if (channel_index >= channels_) {
            throw std::out_of_range("Invalid channel index");
        }

        return std::max(pimpl_->true_peak_[channel_index], pimpl_->sample_peak_[channel_index]);
    }

    double Meter::lastTruePeak(unsigned int channel_index) const
    {
        if (channel_index >= channels_) {
            throw std::out_of_range("Invalid channel index");
        }
        if (pimpl_->interpolator_.has_value()) {
            return std::max(pimpl_->interpolator_->peak(channel_index),
                            pimpl_->last_sample_peak_[channel_index]);
        }
        return pimpl_->last_sample_peak_[channel_index];
    }

    double Meter::samplePeak() const
    {
        return *std::max_element(pimpl_->sample_peak_.cbegin(), pimpl_->sample_peak_.cend());
    }

    double Meter::lastSamplePeak() const
    {
        return *std::max_element(pimpl_->last_sample_peak_.cbegin(), pimpl_->last_sample_peak_.cend());
    }

    double Meter::truePeak() const
    {
        return std::max(*std::max_element(pimpl_->true_peak_.cbegin(), pimpl_->true_peak_.cend()), samplePeak());
    }

    double Meter::lastTruePeak() const
    {
        if (pimpl_->interpolator_.has_value()) {
            return std::max(pimpl_->interpolator_->peak(), lastSamplePeak());
        }
        return lastSamplePeak();
    }

    double Meter::loudnessRangeMultipleHist(const std::vector<const Meter*>& meters)
    {
        std::vector<const HistogramCalculator*> hists;
        hists.reserve(meters.size());
        for (const auto& meter : meters) {
            hists.push_back(dynamic_cast<const HistogramCalculator*>(meter->pimpl_->bs1770_calculator_.get()));
        }
        return HistogramCalculator::loudnessRangeMultiple(hists);
    }

    double Meter::loudnessRangeMultipleBlocks(const std::vector<const Meter*>& meters)
    {
        std::vector<const BlockListCalculator*> lists;
        lists.reserve(meters.size());
        for (const auto& meter : meters) {
            lists.push_back(dynamic_cast<BlockListCalculator*>(meter->pimpl_->bs1770_calculator_.get()));
        }
        return BlockListCalculator::loudnessRangeMultiple(lists);
    }

    double Meter::loudnessGlobalMultiple(const std::vector<const Meter*>& meters)
    {
        double gated_loudness = 0.0;
        double relative_threshold = 0.0;
        std::size_t above_thresh_counter = 0;

        for (const auto& meter : meters) {
            auto value = meter->pimpl_->bs1770_calculator_->blockCountAndSum();
            relative_threshold += value.sum;
            above_thresh_counter += value.count;
        }
        if (above_thresh_counter == 0) {
            return -HUGE_VAL;
        }

        relative_threshold /= static_cast<double>(above_thresh_counter);
        relative_threshold *= relative_gate_factor;

        above_thresh_counter = 0;
        for (const auto& meter : meters) {
            auto value = meter->pimpl_->bs1770_calculator_->loudness(relative_threshold);
            above_thresh_counter += value.count;
            gated_loudness += value.sum;
        }
        if (above_thresh_counter == 0) {
            return -HUGE_VAL;
        }
        gated_loudness /= static_cast<double>(above_thresh_counter);
        return energyToLoudness(gated_loudness);
    }
}  // namespace loudness::detail
