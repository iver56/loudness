/* See LICENSE file for copyright and license details. */

#include "interpolator-avx2.hpp"

#ifdef LOUDNESS_HAS_AVX2_KERNEL

#include <immintrin.h>

/* Enable AVX2 only for the code below, so that everything else still runs on any x86-64 CPU.
 * MSVC does not need this, as it always allows AVX2 intrinsics. */
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma")
#endif

#include "loudness/detail/interpolator-kernel.hpp"

namespace loudness::detail {
    namespace {
        struct Avx2 {
            using Vector = __m256;
            static constexpr std::size_t width = 8;

            static Vector broadcast(float value) { return _mm256_set1_ps(value); }
            static Vector load(const float* src) { return _mm256_loadu_ps(src); }
            static void store(float* dst, Vector a) { _mm256_storeu_ps(dst, a); }
            static Vector add(Vector a, Vector b) { return _mm256_add_ps(a, b); }
            static Vector sub(Vector a, Vector b) { return _mm256_sub_ps(a, b); }
            static Vector mul(Vector a, Vector b) { return _mm256_mul_ps(a, b); }
            /** a * b + c */
            static Vector mulAdd(Vector a, Vector b, Vector c) { return _mm256_fmadd_ps(a, b, c); }
            static Vector abs(Vector a) { return _mm256_andnot_ps(_mm256_set1_ps(-0.f), a); }
            /** b if a is NaN */
            static Vector max(Vector a, Vector b) { return _mm256_max_ps(a, b); }
            static int anyGreater(Vector a, Vector b)
            {
                return _mm256_movemask_ps(_mm256_cmp_ps(a, b, _CMP_GT_OQ));
            }
        };
    }  // namespace

    void findPeaksAvx2(const InterpolationFilter& filter, const float* src, std::size_t channels, std::size_t frames,
                       float* sample_peak, float* true_peak)
    {
        findPeaksWith<Avx2, 4>(filter, src, channels, frames, sample_peak, true_peak);
    }

    void findSamplePeaksAvx2(const float* src, std::size_t channels, std::size_t frames, float* sample_peak)
    {
        samplePeakKernel<Avx2, 4>(src, channels, frames, sample_peak);
    }
}  // namespace loudness::detail

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#endif  // LOUDNESS_HAS_AVX2_KERNEL
