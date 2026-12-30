/* See LICENSE file for copyright and license details. */

#include "k-filter-avx2.hpp"

#ifdef LOUDNESS_HAS_AVX2_KERNEL

#include <immintrin.h>

#include <cstdint>
#include <type_traits>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace loudness::detail {
    bool cpuSupportsAvx2() noexcept
    {
#if defined(_MSC_VER) && !defined(__clang__)
        int info[4];
        __cpuid(info, 0);
        if (info[0] < 7) return false;
        __cpuid(info, 1);
        constexpr int fma = 1 << 12;
        constexpr int osxsave = 1 << 27;
        if ((info[2] & fma) == 0 || (info[2] & osxsave) == 0) return false;
        /* The operating system has to preserve the XMM and YMM registers */
        if ((_xgetbv(0) & 6) != 6) return false;
        __cpuidex(info, 7, 0);
        constexpr int avx2 = 1 << 5;
        return (info[1] & avx2) != 0;
#else
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
    }
}  // namespace loudness::detail

/* Enable AVX2 only for the code below, so that everything else still runs on any x86-64 CPU.
 * MSVC does not need this, as it always allows AVX2 intrinsics. */
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma")
#endif

#include "loudness/detail/k-filter-kernel.hpp"

namespace loudness::detail {
    namespace {
        static_assert(KFilter::num_lanes == 4);

        struct Avx2 {
            using Vector = __m256d;
            static constexpr std::size_t width = 4;

            static Vector broadcast(double value) { return _mm256_set1_pd(value); }
            static Vector load(const double* src) { return _mm256_loadu_pd(src); }
            static void store(double* dst, Vector a) { _mm256_storeu_pd(dst, a); }
            static Vector gather(const float* const* src, std::size_t i)
            {
                const __m128 low = _mm_unpacklo_ps(_mm_load_ss(src[0] + i), _mm_load_ss(src[1] + i));
                const __m128 high = _mm_unpacklo_ps(_mm_load_ss(src[2] + i), _mm_load_ss(src[3] + i));
                return _mm256_cvtps_pd(_mm_movelh_ps(low, high));
            }
            template <typename T>
            static Vector gather(const T* const* src, std::size_t i)
            {
                return _mm256_setr_pd(static_cast<double>(src[0][i]), static_cast<double>(src[1][i]),
                                      static_cast<double>(src[2][i]), static_cast<double>(src[3][i]));
            }
            static Vector add(Vector a, Vector b) { return _mm256_add_pd(a, b); }
            static Vector sub(Vector a, Vector b) { return _mm256_sub_pd(a, b); }
            static Vector mul(Vector a, Vector b) { return _mm256_mul_pd(a, b); }
            /** a * b + c */
            static Vector mulAdd(Vector a, Vector b, Vector c) { return _mm256_fmadd_pd(a, b, c); }
            /** c - a * b */
            static Vector negMulAdd(Vector a, Vector b, Vector c) { return _mm256_fnmadd_pd(a, b, c); }
        };
    }  // namespace

    template <typename T>
    void filterLanesAvx2(const KFilter::Coefficients& coefficients, double scale, KFilter::LaneState& state,
                         const T* const* src, std::size_t stride, std::size_t frames, double* energy, double* squared)
    {
        if (squared != nullptr) {
            kFilterKernel<Avx2, 1, true>(coefficients, scale, state, src, stride, frames, energy, squared);
        }
        else {
            kFilterKernel<Avx2, 1, false>(coefficients, scale, state, src, stride, frames, energy, squared);
        }
    }

#define LOUDNESS_INSTANTIATE(T)                                                                                  \
    template void filterLanesAvx2<T>(const KFilter::Coefficients&, double, KFilter::LaneState&, const T* const*, \
                                     std::size_t, std::size_t, double*, double*);
    LOUDNESS_INSTANTIATE(float)
    LOUDNESS_INSTANTIATE(double)
    LOUDNESS_INSTANTIATE(std::int16_t)
    LOUDNESS_INSTANTIATE(std::int32_t)
#undef LOUDNESS_INSTANTIATE
}  // namespace loudness::detail

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#endif  // LOUDNESS_HAS_AVX2_KERNEL
