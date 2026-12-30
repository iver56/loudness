/* See LICENSE file for copyright and license details. */

#include "k-filter.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <gcem.hpp>
#include <limits>
#include <numbers>

#include "loudness/detail/k-filter-avx2.hpp"
#include "loudness/detail/k-filter-kernel.hpp"
#include "loudness/utils.hpp"

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace loudness {
    namespace {
        /* See kFilterKernel for a description of these. mulAdd(a, b, c) = a * b + c, negMulAdd(a, b, c) = c - a * b */
        struct Scalar {
            using Vector = double;
            static constexpr std::size_t width = 1;

            static Vector broadcast(double value) { return value; }
            static Vector load(const double* src) { return *src; }
            static void store(double* dst, Vector a) { *dst = a; }
            template <typename T>
            static Vector gather(const T* const* src, std::size_t i)
            {
                return static_cast<double>(src[0][i]);
            }
            static Vector add(Vector a, Vector b) { return a + b; }
            static Vector sub(Vector a, Vector b) { return a - b; }
            static Vector mul(Vector a, Vector b) { return a * b; }
            static Vector mulAdd(Vector a, Vector b, Vector c) { return a * b + c; }
            static Vector negMulAdd(Vector a, Vector b, Vector c) { return c - a * b; }
        };

#if defined(__SSE2_MATH__) || defined(_M_X64) || _M_IX86_FP >= 2
        /** Always available on x86-64 */
        struct Sse2 {
            using Vector = __m128d;
            static constexpr std::size_t width = 2;

            static Vector broadcast(double value) { return _mm_set1_pd(value); }
            static Vector load(const double* src) { return _mm_loadu_pd(src); }
            static void store(double* dst, Vector a) { _mm_storeu_pd(dst, a); }
            static Vector gather(const float* const* src, std::size_t i)
            {
                return _mm_cvtps_pd(_mm_unpacklo_ps(_mm_load_ss(src[0] + i), _mm_load_ss(src[1] + i)));
            }
            template <typename T>
            static Vector gather(const T* const* src, std::size_t i)
            {
                return _mm_setr_pd(static_cast<double>(src[0][i]), static_cast<double>(src[1][i]));
            }
            static Vector add(Vector a, Vector b) { return _mm_add_pd(a, b); }
            static Vector sub(Vector a, Vector b) { return _mm_sub_pd(a, b); }
            static Vector mul(Vector a, Vector b) { return _mm_mul_pd(a, b); }
            static Vector mulAdd(Vector a, Vector b, Vector c) { return add(mul(a, b), c); }
            static Vector negMulAdd(Vector a, Vector b, Vector c) { return sub(c, mul(a, b)); }
        };
        using DefaultOps = Sse2;
#elif defined(__aarch64__) || defined(_M_ARM64)
        /** Always available on 64-bit ARM */
        struct Neon {
            using Vector = float64x2_t;
            static constexpr std::size_t width = 2;

            static Vector broadcast(double value) { return vdupq_n_f64(value); }
            static Vector load(const double* src) { return vld1q_f64(src); }
            static void store(double* dst, Vector a) { vst1q_f64(dst, a); }
            static Vector gather(const float* const* src, std::size_t i)
            {
                return vcvt_f64_f32(vld1_lane_f32(src[1] + i, vld1_dup_f32(src[0] + i), 1));
            }
            template <typename T>
            static Vector gather(const T* const* src, std::size_t i)
            {
                const double values[width] = {static_cast<double>(src[0][i]), static_cast<double>(src[1][i])};
                return load(values);
            }
            static Vector add(Vector a, Vector b) { return vaddq_f64(a, b); }
            static Vector sub(Vector a, Vector b) { return vsubq_f64(a, b); }
            static Vector mul(Vector a, Vector b) { return vmulq_f64(a, b); }
            static Vector mulAdd(Vector a, Vector b, Vector c) { return vfmaq_f64(c, a, b); }
            static Vector negMulAdd(Vector a, Vector b, Vector c) { return vfmsq_f64(c, a, b); }
        };
        using DefaultOps = Neon;
#else
        using DefaultOps = Scalar;
#endif
        constexpr std::size_t lane_vectors = KFilter::num_lanes / DefaultOps::width;
    }  // namespace

    KFilter::KFilter(double samplerate, unsigned int channels) : state_(channels, State<1>{})
    {
        assert(samplerate > 0);
        constexpr double f0 = 1681.974450955533;
        constexpr double G = 3.999843853973347;
        constexpr double Vh = gcem::pow(10.0, G / 20.0);
        constexpr double Vb = gcem::pow(Vh, 0.4996667741545416);
        constexpr double Q = 0.7071752369554196;

        double K = std::tan(std::numbers::pi * f0 / samplerate);

        const double a0 = 1.0 + K / Q + K * K;

        const std::array<double, 3> pb{(Vh + Vb * K / Q + K * K) / a0, 2.0 * (K * K - Vh) / a0,
                                       (Vh - Vb * K / Q + K * K) / a0};

        coefficients_.energy_gain = pb[0] * pb[0];
        coefficients_.shelf_a1 = 2.0 * (K * K - 1.0) / a0;
        coefficients_.shelf_a2 = (1.0 - K / Q + K * K) / a0;
        coefficients_.shelf_b1 = pb[1] / pb[0];
        coefficients_.shelf_b2 = pb[2] / pb[0];

        constexpr double f0_2 = 38.13547087602444;
        constexpr double Q_2 = 0.5003270373238773;
        K = std::tan(std::numbers::pi * f0_2 / samplerate);

        const double a0_2 = 1.0 + K / Q_2 + K * K;
        const double a2 = (1.0 - K / Q_2 + K * K) / a0_2;
        /* Simplified expression for 1 + a1 + a2, which would lose precision if calculated directly */
        coefficients_.highpass_c = 4.0 * K * K / a0_2;
        coefficients_.highpass_d = a2 - coefficients_.highpass_c;
    }

    template <typename T>
    void KFilter::filter(const T* src, std::size_t stride, std::size_t frames, std::size_t channel, double* squared)
    {
        constexpr double scale = 1.0 / getScalingFactor<T>();
        double energy = 0.0;
        detail::kFilterKernel<Scalar, 1, true>(coefficients_, scale, state_[channel], &src, stride, frames, &energy,
                                               squared);
    }

    template <typename T>
    void KFilter::filterLanes(LaneState& state, const T* const* src, std::size_t stride, std::size_t frames,
                              double* energy, double* squared) const
    {
        constexpr double scale = 1.0 / getScalingFactor<T>();
#ifdef LOUDNESS_HAS_AVX2_KERNEL
        static const bool use_avx2 = detail::cpuSupportsAvx2();
        if (use_avx2) {
            detail::filterLanesAvx2(coefficients_, scale, state, src, stride, frames, energy, squared);
            return;
        }
#endif
        if (squared != nullptr) {
            detail::kFilterKernel<DefaultOps, lane_vectors, true>(coefficients_, scale, state, src, stride, frames,
                                                                  energy, squared);
        }
        else {
            detail::kFilterKernel<DefaultOps, lane_vectors, false>(coefficients_, scale, state, src, stride, frames,
                                                                   energy, squared);
        }
    }

#define LOUDNESS_INSTANTIATE(T)                                                                                    \
    template void KFilter::filter<T>(const T*, std::size_t, std::size_t, std::size_t, double*);                    \
    template void KFilter::filterLanes<T>(LaneState&, const T* const*, std::size_t, std::size_t, double*, double*) \
        const;
    LOUDNESS_INSTANTIATE(float)
    LOUDNESS_INSTANTIATE(double)
    LOUDNESS_INSTANTIATE(std::int16_t)
    LOUDNESS_INSTANTIATE(std::int32_t)
#undef LOUDNESS_INSTANTIATE

    KFilter::LaneState KFilter::laneState(std::size_t channel) const
    {
        const auto& source = state_[channel];
        LaneState state{};
        state.shelf1[0] = source.shelf1[0];
        state.shelf2[0] = source.shelf2[0];
        state.sum[0] = source.sum[0];
        state.difference[0] = source.difference[0];
        return state;
    }

    void KFilter::continueFromLastLane(std::size_t channel, const LaneState& state)
    {
        auto& target = state_[channel];
        target.shelf1[0] = state.shelf1[num_lanes - 1];
        target.shelf2[0] = state.shelf2[num_lanes - 1];
        target.sum[0] = state.sum[num_lanes - 1];
        target.difference[0] = state.difference[num_lanes - 1];
    }

    void KFilter::manuallyFTZ(std::size_t channel)
    {
        auto& state = state_[channel];
        for (double* value : {state.shelf1, state.shelf2, state.sum, state.difference}) {
            if (std::abs(*value) < std::numeric_limits<double>::min()) {
                *value = 0.0;
            }
        }
    }
}  // namespace loudness
