/* See LICENSE file for copyright and license details. */

#ifndef LIBLOUDNESS_INTERPOLATOR_AVX2_HPP
#define LIBLOUDNESS_INTERPOLATOR_AVX2_HPP

#include <cstddef>

#include "loudness/detail/k-filter-avx2.hpp"
#include "loudness/interpolator.hpp"

#ifdef LOUDNESS_HAS_AVX2_KERNEL
namespace loudness::detail {
    /** Same as peakKernel, for at least 32 frames. Can only be used if cpuSupportsAvx2(). */
    void findPeaksAvx2(const InterpolationFilter& filter, const float* src, std::size_t channels, std::size_t frames,
                       float* sample_peak, float* true_peak);
    /** Same as samplePeakKernel, for at least 32 frames. Can only be used if cpuSupportsAvx2(). */
    void findSamplePeaksAvx2(const float* src, std::size_t channels, std::size_t frames, float* sample_peak);
}  // namespace loudness::detail
#endif

#endif  // LIBLOUDNESS_INTERPOLATOR_AVX2_HPP
