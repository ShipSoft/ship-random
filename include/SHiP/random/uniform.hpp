// SPDX-FileCopyrightText: 2026 CERN for the benefit of the SHiP Collaboration
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/// @file
/// @brief Uniform deviates in [0, 1) from any generator whose words fill 32 or
/// 64 bits.
///
/// The standard library leaves the conversion of raw words into floating-point
/// numbers (std::generate_canonical and the distributions built on it) to each
/// implementation, so libstdc++ and libc++ can turn the same words into
/// different numbers. These functions spell the conversion out, so the same
/// words give the same uniforms everywhere, whichever generator produced them.

#pragma once

#include <SHiP/random/precision.hpp>
#include <cstdint>
#include <limits>
#include <random>

namespace SHiP::random {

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

/// Uniform in [0, 1), with 32 bits of resolution: one 32-bit word, or the top
/// 32 bits of one 64-bit word, times 2^-32. Both steps are exact, so the result
/// is the word over 2^32 with no rounding. For a PhiloxRng it equals
/// rng.uniform().
template <FullWordGenerator G>
[[nodiscard]] double uniform(G& g) {
    std::uint64_t word = g();
    if constexpr (!detail::kWords32<G>) {
        word >>= 32U;  // the top 32 bits of a 64-bit word
    }
    return static_cast<double>(word) * 0x1p-32;
}

/// Uniform in [0, 1) with full double resolution: the top 53 bits of one 64-bit
/// word, or of two consecutive 32-bit words, the first one high.
///
/// For a PhiloxRng the overload in philox_rng.hpp is chosen instead. It returns
/// rng.uniform53(), which skips the last word of Philox's four-word block
/// rather than straddle two blocks. This function cannot see the block, so
/// without the overload, free and member calls interleaved on one generator
/// could draw different numbers.
template <FullWordGenerator G>
[[nodiscard]] double uniform53(G& g) {
    std::uint64_t bits = g();
    if constexpr (detail::kWords32<G>) {
        // The high word was drawn above, in a statement of its own, so the
        // order is the same on every compiler.
        std::uint64_t const lo = g();
        bits = (bits << 32U) | lo;
    }
    return static_cast<double>(bits >> 11U) * 0x1p-53;
}

/// uniform(g) or uniform53(g), as `precision` asks.
template <FullWordGenerator G>
[[nodiscard]] double uniform(G& g, Precision precision) {
    return precision == Precision::Bits53 ? uniform53(g) : uniform(g);
}

}  // namespace SHiP::random
