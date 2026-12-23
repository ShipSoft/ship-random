// SPDX-FileCopyrightText: 2026 CERN for the benefit of the SHiP Collaboration
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/// @file
/// @brief Uniform deviates in [0, 1) from any generator whose words fill 32 or
/// 64 bits, plus pure word-to-double conversion primitives.
///
/// The standard library leaves the conversion of raw words into floating-point
/// numbers (std::generate_canonical and the distributions built on it) to each
/// implementation, so libstdc++ and libc++ can turn the same words into
/// different numbers. These functions spell the conversion out, so the same
/// words give the same uniforms everywhere, whichever generator produced them.

#pragma once

#include <SHiP/random/precision.hpp>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <random>

namespace SHiP::random {

/// Domain validation error returned by fallible distribution `create()`
/// factories.
enum class DistributionError : std::uint8_t {
    InvalidAlpha,   ///< `alpha` is NaN or below 1 for Wilson–Hilferty gamma/beta
    InvalidZeta,    ///< `zeta` is NaN or below 1 for Wilson–Hilferty beta
    InvalidScale,   ///< `scale` is non-finite or negative, or `scale * alpha` overflows
    InvalidSigma,   ///< `sigma` is NaN or negative
    InvalidBounds,  ///< `lo`, `hi`, or `hi - lo` is non-finite, or `lo > hi`
    InvalidMean,    ///< `mean` is non-finite (`Gaussian`/`Poisson`), negative, or > kMaxPoissonMean
};

/// A UniformRandomBitGenerator whose words are full 32-bit or 64-bit integers,
/// from 0 to 2^32 - 1 or 2^64 - 1: PhiloxRng, std::mt19937, std::mt19937_64 and
/// most modern engines. Every bit of such a word is uniform, so the functions
/// below can turn it into a double without rejection. Generators with other
/// ranges, such as std::minstd_rand, are not accepted.
template <class G>
concept FullWordGenerator = std::uniform_random_bit_generator<G> && G::min() == 0 &&
                            (G::max() == std::numeric_limits<std::uint32_t>::max() ||
                             G::max() == std::numeric_limits<std::uint64_t>::max());

namespace detail {

template <FullWordGenerator G>
inline constexpr bool kWords32 = G::max() == std::numeric_limits<std::uint32_t>::max();

}  // namespace detail

/// Convert a single uniform 32-bit word into a double in [0, 1). Both the cast
/// and scaling by 2^-32 are exact in IEEE-754 binary64 (no rounding).
[[nodiscard]] constexpr double to_uniform(std::uint32_t word) noexcept {
    return static_cast<double>(word) * 0x1p-32;
}

/// Convert a single uniform 32-bit word into a double in [lo, hi). Uses
/// std::fma so the result is bit-identical across architectures and flags.
[[nodiscard]] constexpr double to_uniform(std::uint32_t word, double lo, double hi) noexcept {
    return std::fma(hi - lo, to_uniform(word), lo);
}

/// Convert the top 53 bits of a uniform 64-bit word into a double in [0, 1).
/// Exact, with no rounding.
[[nodiscard]] constexpr double to_uniform53(std::uint64_t word) noexcept {
    return static_cast<double>(word >> 11U) * 0x1p-53;
}

/// A single 32-bit word does not hold 53 bits. Without this, it would widen to
/// 64 bits and give a value below 2^-32.
template <std::same_as<std::uint32_t> Word>
double to_uniform53(Word word) = delete;

/// Combine two consecutive uniform 32-bit words (`hi` first, `lo` second) into
/// a full 53-bit double in [0, 1). Exact, with no rounding.
[[nodiscard]] constexpr double to_uniform53(std::uint32_t hi, std::uint32_t lo) noexcept {
    return to_uniform53((static_cast<std::uint64_t>(hi) << 32U) | static_cast<std::uint64_t>(lo));
}

/// Combine two consecutive uniform 32-bit words into a 53-bit double in
/// [lo_bound, hi_bound) via std::fma.
[[nodiscard]] constexpr double to_uniform53(std::uint32_t hi, std::uint32_t lo, double lo_bound,
                                            double hi_bound) noexcept {
    return std::fma(hi_bound - lo_bound, to_uniform53(hi, lo), lo_bound);
}

/// Uniform in [0, 1), with 32 bits of resolution: one 32-bit word, or the top
/// 32 bits of one 64-bit word, times 2^-32. Both steps are exact, so the result
/// is the word over 2^32 with no rounding.
template <FullWordGenerator G>
[[nodiscard]] double uniform(G& g) noexcept(noexcept(g())) {
    std::uint64_t word = g();
    if constexpr (!detail::kWords32<G>) {
        word >>= 32U;  // the top 32 bits of a 64-bit word
    }
    return to_uniform(static_cast<std::uint32_t>(word));
}

/// Uniform in [0, 1) with full double resolution: the top 53 bits of one 64-bit
/// word, or of two consecutive 32-bit words, the first one high.
template <FullWordGenerator G>
[[nodiscard]] double uniform53(G& g) noexcept(noexcept(g())) {
    if constexpr (detail::kWords32<G>) {
        // Draw high word first in its own statement so evaluation order is fixed.
        auto const hi = static_cast<std::uint32_t>(g());
        auto const lo = static_cast<std::uint32_t>(g());
        return to_uniform53(hi, lo);
    } else {
        return to_uniform53(static_cast<std::uint64_t>(g()));
    }
}

/// Compile-time precision uniform draw in [0, 1): zero runtime branch.
template <Precision P, FullWordGenerator G>
[[nodiscard]] double uniform(G& g) noexcept(noexcept(g())) {
    if constexpr (P == Precision::Bits53) {
        return uniform53(g);
    } else {
        return uniform(g);
    }
}

/// uniform(g) or uniform53(g), as `precision` asks.
template <FullWordGenerator G>
[[nodiscard]] double uniform(G& g, Precision precision) noexcept(noexcept(g())) {
    return precision == Precision::Bits53 ? uniform53(g) : uniform(g);
}

}  // namespace SHiP::random
