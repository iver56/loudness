/* See LICENSE file for copyright and license details. */

#ifndef LIBLOUDNESS_KFILTER_AVX2_HPP
#define LIBLOUDNESS_KFILTER_AVX2_HPP

#include <cstddef>

#include "loudness/k-filter.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#define LOUDNESS_HAS_AVX2_KERNEL

namespace loudness::detail {
    /** Whether filterLanesAvx2 can be used. It also needs FMA. */
    [[nodiscard]] bool cpuSupportsAvx2() noexcept;

    /** Same as KFilter::filterLanes. Integer samples are multiplied by scale. */
    template <typename T>
    void filterLanesAvx2(const KFilter::Coefficients& coefficients, double scale, KFilter::LaneState& state,
                         const T* const* src, std::size_t stride, std::size_t frames, double* energy, double* squared);
}  // namespace loudness::detail
#endif

#endif  // LIBLOUDNESS_KFILTER_AVX2_HPP
