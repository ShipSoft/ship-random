// SPDX-FileCopyrightText: 2026 CERN for the benefit of the SHiP Collaboration
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/// @file
/// @brief Counter-based random number generator for reproducible, thread-safe
/// event processing.
///
/// Random123 Philox 4x32 is deterministic per seed with no shared state, so
/// each event seeds a fresh instance and the result is reproducible and
/// thread-safe by construction.
///
/// The counter advances sequentially (ctr[0]++ per 4-word block) and the
/// Philox output block is buffered; uniform() returns successive words of the
/// buffered output, which preserves Philox's guaranteed period.
///
/// The draws are part of the physics output of every package that uses this
/// class: changing how a value is computed changes simulated, digitised and
/// reconstructed events. tests/philox_rng_test.cpp pins the sequences.
///
/// Random123 is only used in src/philox_rng.cpp, so code that includes this
/// header does not need it.

#pragma once

#include <SHiP/random/precision.hpp>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace SHiP::random {

/// One block of Philox 4x32-10 (Random123's Philox4x32 with its default 10
/// rounds): maps a 128-bit counter and a 64-bit key to 128 random bits. Gives
/// the same words as r123::Philox4x32{}(ctr, key), so code that called
/// Random123 directly can switch to this without changing its output.
/// PhiloxRng draws from the same function.
///
/// It is not called philox4x32 because Random123 defines a function-like
/// macro of that name, which would break any file that includes both.
std::array<std::uint32_t, 4> philox_block(std::array<std::uint32_t, 4> const& ctr,
                                          std::array<std::uint32_t, 2> const& key);

// Every multiply-add below is written as std::fma. Left as a * b + c, the
// compiler may or may not fuse it depending on the target and flags (aarch64
// and x86 with -mfma fuse it, plain x86-64 does not), so the same seed would
// give different bits on different machines. std::fma rounds once everywhere.

class PhiloxRng {
   public:
    /// key_hi selects an independent stream, so different generators seeded
    /// with the same seed draw uncorrelated sequences. substream initializes
    /// the counter, giving each (seed, key_hi, substream) triple a disjoint
    /// counter range. Use it for per-event sub-streams of one seed without
    /// perturbing the key (a key derived as seed ^ event would collide across
    /// seeds: XOR is not injective in (seed, event)).
    ///
    /// The sub-stream index is 64 bits wide, split over counter words 1 (low)
    /// and 2 (high), so event numbers beyond 2^32 don't wrap onto earlier
    /// events. Indices below 2^32 leave word 2 at zero.
    explicit PhiloxRng(std::uint32_t seed, std::uint32_t key_hi = 0xBEEFCAFE,
                       std::uint64_t substream = 0)
        : key_{{seed, key_hi}},
          ctr_{{0, static_cast<std::uint32_t>(substream),
                static_cast<std::uint32_t>(substream >> 32u), 0}} {}

    /// @name UniformRandomBitGenerator interface
    /// Lets PhiloxRng drive the standard library: std::shuffle,
    /// std::uniform_int_distribution and the like. Each call returns the next
    /// raw 32-bit Philox word from the same buffer the draw methods use, so it
    /// consumes exactly what one uniform() would. The algorithms of the
    /// standard distributions are left to the implementation, so their
    /// results can differ between standard libraries even though the words
    /// fed to them do not.
    /// @{
    using result_type = std::uint32_t;
    static constexpr result_type min() { return std::numeric_limits<result_type>::min(); }
    static constexpr result_type max() { return std::numeric_limits<result_type>::max(); }
    [[nodiscard]] result_type operator()() {
        if (idx_ >= buf_.size()) {
            refill();
        }
        // The refill above keeps idx_ below 4.
        // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-constant-array-index)
        return buf_[idx_++];
    }
    /// @}

    /// Uniform in [0, 1), with 32 bits of resolution.
    ///
    /// 0x1p-32 is the hexadecimal floating-point literal for 2^-32. Both
    /// steps are exact: a double's 53-bit significand holds any 32-bit word,
    /// and scaling by a power of two only shifts the exponent. The result is
    /// exactly word / 2^32, with no rounding.
    [[nodiscard]] double uniform() { return static_cast<double>((*this)()) * 0x1p-32; }

    /// Uniform in [lo, hi), with 32 bits of resolution.
    [[nodiscard]] double uniform(double lo, double hi) { return std::fma(hi - lo, uniform(), lo); }

    /// Uniform in [0, 1) with full double resolution: combines two consecutive
    /// 32-bit Philox words into a 64-bit integer and keeps the top 53 bits.
    /// Use it when the sampled range spans many orders of magnitude (e.g.
    /// ps-scale jitter within a multi-second spill), where uniform() is too
    /// coarse. If only one word is left in the buffer, it is skipped. The
    /// skip depends only on the buffer position, never on the word's value,
    /// so the words that are used stay independent and uniform.
    [[nodiscard]] double uniform53() {
        if (idx_ + 2 > buf_.size()) {
            refill();
        }
        // The refill above keeps idx_ below 3, so both reads are in bounds.
        // NOLINTBEGIN(cppcoreguidelines-pro-bounds-constant-array-index)
        std::uint64_t const hi = buf_[idx_++];
        std::uint64_t const lo = buf_[idx_++];
        // NOLINTEND(cppcoreguidelines-pro-bounds-constant-array-index)
        std::uint64_t const bits = (hi << 32U) | lo;
        return static_cast<double>(bits >> 11U) * 0x1p-53;
    }

    /// Uniform in [lo, hi) with full double resolution.
    [[nodiscard]] double uniform53(double lo, double hi) {
        return std::fma(hi - lo, uniform53(), lo);
    }

    /// Gaussian deviate by the Box–Muller transform, cosine branch only (two
    /// uniforms per deviate). The first draw is flipped from [0, 1) to (0, 1]
    /// to keep the log argument nonzero.
    [[nodiscard]] double gaussian(double mean, double sigma,
                                  Precision precision = Precision::Bits32) {
        double const u1 = 1.0 - draw(precision);
        double const u2 = draw(precision);
        return std::fma(sigma * std::sqrt(-2.0 * std::log(u1)),
                        std::cos(2.0 * std::numbers::pi * u2), mean);
    }

    /// Approximate gamma deviate by the Wilson–Hilferty (1931) cube of a
    /// Gaussian. The gamma distribution itself is close to Gaussian by
    /// alpha ~ 10. Throws std::invalid_argument for alpha < 1.
    [[nodiscard]] double gamma_wh(double alpha, double scale = 1.0,
                                  Precision precision = Precision::Bits32) {
        if (alpha < 1.0) {
            throw std::invalid_argument(
                "Provided alpha for gamma function approximation is less than 1. Consider using an "
                "exact gamma function for this instance.");
        }
        double const a = 1.0 - (1.0 / (9.0 * alpha));
        double const b = 1.0 / (3.0 * std::sqrt(alpha));

        double x = 0.0;
        while (x <= 0.0) {
            x = std::fma(b, gaussian(0.0, 1.0, precision), a);
        }

        return scale * alpha * x * x * x;
    }

    /// Approximate beta deviate from two gamma_wh() draws, for speed. Not
    /// appropriate for very small alpha or zeta.
    [[nodiscard]] double beta_dist_approx(double alpha, double zeta,
                                          Precision precision = Precision::Bits32) {
        double const x = gamma_wh(alpha, 1.0, precision);
        double const y = gamma_wh(zeta, 1.0, precision);

        if (x == 0.0 && y == 0.0) {
            return alpha >= zeta ? 1.0 : 0.0;  // both underflowed
        }
        if (x >= y) {
            return 1.0 / (1.0 + (y / x));
        }
        double const r = x / y;
        return r / (1.0 + r);
    }

   private:
    void refill() {
        buf_ = philox_block(ctr_, key_);
        ctr_[0]++;
        idx_ = 0;
    }

    double draw(Precision precision) {
        return precision == Precision::Bits53 ? uniform53() : uniform();
    }

    std::array<std::uint32_t, 2> key_;
    std::array<std::uint32_t, 4> ctr_;
    std::array<std::uint32_t, 4> buf_{};
    std::size_t idx_ = 4;
};

/// The free uniform53(g) of uniform.hpp, for a PhiloxRng: rng.uniform53(), so
/// that free and member calls draw the same numbers however they are
/// interleaved. Being a better match than the template, it is also what
/// uniform(rng, Precision::Bits53) and poisson() draw.
[[nodiscard]] inline double uniform53(PhiloxRng& rng) {
    return rng.uniform53();
}

}  // namespace SHiP::random
