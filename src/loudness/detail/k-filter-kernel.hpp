/* See LICENSE file for copyright and license details. */

#ifndef LIBLOUDNESS_KFILTER_KERNEL_HPP
#define LIBLOUDNESS_KFILTER_KERNEL_HPP

#include <cstddef>
#include <type_traits>

#include "loudness/k-filter.hpp"

namespace loudness::detail {
    /* The kernel is compiled once per instruction set. The anonymous namespace keeps those versions apart. For the same
     * reason, do not use any inline functions from the standard library here: the linker keeps only one version of
     * those, and that may be the one that does not run on older CPUs. */
    namespace {
        /**
         * @brief K-filter several independent signals
         *
         * Ops defines the instruction set: a native Vector type with a given width, and functions that work on it. It
         * is deliberately not a class that wraps a vector, because MSVC would keep copying that to and from the stack.
         *
         * With several vectors, the CPU can work on one of them while it is waiting for the result of another.
         *
         * NB! Critical inner loop, benchmark when modifying anything
         */
        template <class Ops, std::size_t vectors, bool store_squared, typename T>
        void kFilterKernel(const KFilter::Coefficients& coefficients, double scale,
                           KFilter::State<Ops::width * vectors>& state, const T* const* src, std::size_t stride,
                           std::size_t frames, double* energy, double* squared)
        {
            using Vector = typename Ops::Vector;
            const Vector input_scale = Ops::broadcast(scale);
            const Vector energy_gain = Ops::broadcast(coefficients.energy_gain);
            const Vector shelf_a1 = Ops::broadcast(coefficients.shelf_a1);
            const Vector shelf_a2 = Ops::broadcast(coefficients.shelf_a2);
            const Vector shelf_b1 = Ops::broadcast(coefficients.shelf_b1);
            const Vector shelf_b2 = Ops::broadcast(coefficients.shelf_b2);
            const Vector highpass_c = Ops::broadcast(coefficients.highpass_c);
            const Vector highpass_d = Ops::broadcast(coefficients.highpass_d);

            Vector shelf1[vectors];
            Vector shelf2[vectors];
            Vector sum[vectors];
            Vector difference[vectors];
            Vector total[vectors];
            for (std::size_t v = 0; v < vectors; ++v) {
                shelf1[v] = Ops::load(state.shelf1 + v * Ops::width);
                shelf2[v] = Ops::load(state.shelf2 + v * Ops::width);
                sum[v] = Ops::load(state.sum + v * Ops::width);
                difference[v] = Ops::load(state.difference + v * Ops::width);
                total[v] = Ops::broadcast(0.0);
            }

            for (std::size_t i = 0; i < frames; ++i) {
                for (std::size_t v = 0; v < vectors; ++v) {
                    /* The most recent state is applied last, to keep the chain of dependent operations short */
                    Vector input = Ops::gather(src + v * Ops::width, i * stride);
                    if constexpr (std::is_integral_v<T>) {
                        input = Ops::mul(input, input_scale);
                    }
                    const Vector shelf0 =
                        Ops::negMulAdd(shelf_a1, shelf1[v], Ops::negMulAdd(shelf_a2, shelf2[v], input));
                    const Vector shelved =
                        Ops::add(shelf0, Ops::mulAdd(shelf_b1, shelf1[v], Ops::mul(shelf_b2, shelf2[v])));
                    shelf2[v] = shelf1[v];
                    shelf1[v] = shelf0;

                    const Vector new_difference =
                        Ops::mulAdd(highpass_d, difference[v], Ops::negMulAdd(highpass_c, sum[v], shelved));
                    const Vector filtered = Ops::sub(new_difference, difference[v]);
                    sum[v] = Ops::add(sum[v], difference[v]);
                    difference[v] = new_difference;

                    total[v] = Ops::mulAdd(filtered, filtered, total[v]);
                    if constexpr (store_squared) {
                        Ops::store(squared + (i * vectors + v) * Ops::width,
                                   Ops::mul(Ops::mul(filtered, filtered), energy_gain));
                    }
                }
            }

            for (std::size_t v = 0; v < vectors; ++v) {
                Ops::store(state.shelf1 + v * Ops::width, shelf1[v]);
                Ops::store(state.shelf2 + v * Ops::width, shelf2[v]);
                Ops::store(state.sum + v * Ops::width, sum[v]);
                Ops::store(state.difference + v * Ops::width, difference[v]);
                Ops::store(energy + v * Ops::width,
                           Ops::mulAdd(total[v], energy_gain, Ops::load(energy + v * Ops::width)));
            }
        }
    }  // namespace
}  // namespace loudness::detail
#endif  // LIBLOUDNESS_KFILTER_KERNEL_HPP
