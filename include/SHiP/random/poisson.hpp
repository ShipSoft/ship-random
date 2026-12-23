// SPDX-FileCopyrightText: 2026 CERN for the benefit of the SHiP Collaboration
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/// @file
/// @brief Poisson deviates, the same on every platform, from generators whose
/// words fill 32 or 64 bits.
///
/// std::poisson_distribution leaves its algorithm to the standard library, so
/// libstdc++ and libc++ draw different counts from the same words. `Poisson<P>`
/// and `poisson()` fix both the algorithm and, through uniform.hpp, the
/// conversion of words into uniforms. `Poisson<P>` additionally precomputes
/// the Knuth threshold or Hörmann PTRS constants once at construction.

#pragma once

#include <SHiP/random/philox_rng.hpp>
#include <SHiP/random/stream.hpp>
#include <SHiP/random/uniform.hpp>
#include <array>
#include <cmath>
#include <cstdint>
#include <expected>
#include <stdexcept>

namespace SHiP::random {

// Every multiply-add below is written as std::fma. Left as a * b + c, the
// compiler may or may not fuse it depending on the target and flags, so the
// same words could give different counts on different machines. std::fma
// rounds once everywhere.

/// Largest mean Poisson accepts. Up to here, every count it can return is an
/// integer that a double holds exactly.
inline constexpr double kMaxPoissonMean = 1e15;

namespace detail {

// Where the 2^-32 grid of Precision::Bits32 uniforms is too coarse. At small
// means, multiplied uniforms give P(k ≥ 1) = 1 - exp(-mean) only to about
// 2^-32 / mean of itself: 7% low at 1e-9, and 0 for every mean below 2^-32.
// At large means, one step of PTRS's u moves its candidate by about
// 2.8 sqrt(mean) 2^-32 counts at the mode and 250 sqrt(mean) 2^-32 at 5σ, so
// neighbouring counts get unequal shares of the grid: 40% at 3σ for a mean of
// 1e15, where some counts beyond 4σ cannot be drawn at all. The thresholds
// below hold the error to 5e-6 of the probability of every count within 4σ of
// the mean, and of P(k ≥ 1) and P(k ≥ 2) at small means. Bits53 keeps it
// under 1e-6 up to kMaxPoissonMean. Further out, the 2^-32 grid of PTRS's v
// still shows against the rarest counts (P(0) is 0.8% high at a mean of 25,
// where it is 1.4e-11), but in all it moves about 1e-10 of probability.

/// Below this mean, poisson() counts arrivals (poisson_arrivals), which a
/// 2^-32 grid does not limit, rather than multiplying uniforms.
inline constexpr double kArrivalsBelowMean = 1e-4;

/// From this mean on, poisson() draws 53-bit uniforms whatever the precision
/// asked for.
inline constexpr double kBits53FromMean = 1e4;

inline constexpr double kHalfLog2Pi = 0.91893853320467274178;  // log(2π) / 2
inline constexpr double kPoissonPtrsThreshold = 10.0;

/// The sum over n = 1 ... 10 of B_2n / (2n (2n - 1)) / x^(2n - 2): divided by
/// x, it is what Stirling's formula for log Γ(x) misses. Ten terms keep the
/// error near 1e-17 from x = 7 on.
inline double stirling_series(double x) noexcept {
    // B_2n / (2n (2n - 1)) for n = 1 ... 10.
    constexpr std::array<double, 10> kStirling{
        1.0 / 12.0,         -1.0 / 360.0,         1.0 / 1260.0, -1.0 / 1680.0,
        1.0 / 1188.0,       -691.0 / 360360.0,    1.0 / 156.0,  -3617.0 / 122400.0,
        43867.0 / 244188.0, -174611.0 / 125400.0,
    };
    double const inv = 1.0 / x;
    double const inv2 = inv * inv;
    double series = kStirling.back();
    for (auto it = kStirling.rbegin() + 1; it != kStirling.rend(); ++it) {
        series = std::fma(series, inv2, *it);
    }
    return series;
}

/// log(k!), for k ≥ 0: the Stirling series for log Γ(x) at x = k + 1, with
/// arguments below 7 first shifted up by Γ(x) = Γ(x + 1) / x. std::lgamma
/// would do, but glibc's writes the global signgam and so is not safe to call
/// from several threads.
inline double log_factorial(std::int64_t k) noexcept {
    if (k < 2) {
        return 0.0;  // 0! = 1! = 1
    }
    double x = static_cast<double>(k) + 1.0;
    double shifted = 0.0;  // log of the arguments x was shifted past
    while (x < 7.0) {
        shifted += std::log(x);
        x += 1.0;
    }
    // (x - 1/2) log x - x + log(2π)/2 + series / x
    double const lead = std::fma(x - 0.5, std::log(x), kHalfLog2Pi - x);
    return std::fma(stirling_series(x), 1.0 / x, lead) - shifted;
}

/// log(k!) - ((k + 1/2) log k - k + log(2π)/2), the error of Stirling's
/// formula for k!, for k ≥ 1. It is small (1/(12k) and falling), and from
/// k = 7 on it comes from the series directly, not as a difference of two
/// large numbers.
inline double stirling_error(std::int64_t k) noexcept {
    auto const kd = static_cast<double>(k);
    if (k >= 7) {
        return stirling_series(kd) / kd;
    }
    return log_factorial(k) - std::fma(kd + 0.5, std::log(kd), kHalfLog2Pi - kd);
}

/// x log(x / m) + m - x, for x > 0 and m > 0: how far x is from m in the
/// Poisson's log-probability. Near x = m the direct form cancels, so there it
/// is summed as (x - m) v + 2 x (v^3/3 + v^5/5 + ...) with v = (x - m) / (x + m)
/// (C. Loader, "Fast and accurate computation of binomial probabilities",
/// 2000, the method of R's dpois).
inline double poisson_deviance(double x, double m) noexcept {
    if (std::abs(x - m) >= 0.1 * (x + m)) {
        return std::fma(x, std::log(x / m), m - x);
    }
    double const v = (x - m) / (x + m);
    double const v2 = v * v;
    double power = 1.0;   // v^(2j)
    double series = 0.0;  // sum over j ≥ 1 of v^(2j) / (2j + 1)
    // |v| < 0.1, so each term is at least 100 times smaller than the last.
    for (int j = 1; j <= 32; ++j) {
        power *= v2;
        double const next = series + (power / static_cast<double>((2 * j) + 1));
        if (next == series) {
            break;
        }
        series = next;
    }
    return std::fma(x - m, v, 2.0 * x * v * series);
}

/// log of the Poisson probability of k at `mean` > 0, by Loader's saddle-point
/// form -poisson_deviance(k, mean) - log(2π k)/2 - stirling_error(k). Every
/// term is small near the mode, so it stays accurate up to means of 1e15,
/// where k log(mean) - mean - log(k!) would subtract numbers near 3.5e16 whose
/// doubles are 4 apart.
inline double log_poisson_probability(std::int64_t k, double mean) noexcept {
    if (k == 0) {
        return -mean;
    }
    auto const kd = static_cast<double>(k);
    double const half_log_2pi_k = std::fma(0.5, std::log(kd), kHalfLog2Pi);
    return -poisson_deviance(kd, mean) - half_log_2pi_k - stirling_error(k);
}

/// Whether a uniform deviate with unlimited resolution falls below p, for p in
/// [0, 1]: true with probability exactly p, even where p is far below 2^-32. The
/// deviate's binary digits are drawn 32 at a time, one word through uniform(g)
/// each, and compared with p's until they differ, which is almost always at the
/// first word. A double's digits end by 2^-1074, so at most 34 words are drawn.
template <FullWordGenerator G>
bool uniform_below(G& g, double p) {
    // Each step is exact: scaling by a power of two, the fraction of a double,
    // and a 32-bit integer as a double.
    double rest = p;  // p's digits not yet compared, scaled to [0, 1)
    while (rest > 0.0) {
        rest *= 0x1p32;
        double const digits = std::floor(rest);
        rest -= digits;
        double const word = uniform(g) * 0x1p32;
        if (word != digits) {
            return word < digits;
        }
    }
    return false;  // the digits so far match all of p's, so the deviate is at least p
}

// The count as the number of arrivals of a rate-one Poisson process in
// [0, mean). The first comes within the window with probability
// p = 1 - exp(-mean), decided exactly by uniform_below, and then at
// t = -log(1 - p w) for a uniform w; the arrivals after it are those of a
// window of mean - t. One word, plus a word and a uniform per count.
template <FullWordGenerator G>
std::int64_t poisson_arrivals(G& g, double mean, Precision precision) {
    std::int64_t count = 0;
    double rest = mean;
    while (rest > 0.0 && uniform_below(g, -std::expm1(-rest))) {
        ++count;
        rest += std::log1p(std::expm1(-rest) * uniform(g, precision));
    }
    return count;
}

}  // namespace detail

/// Immutable, precomputed Poisson distribution for any mean in
/// `[0, kMaxPoissonMean]` with compile-time uniform precision `P`.
///
/// Precomputes `exp(-mean)` (Knuth multiplication, `1e-4 <= mean < 10`) or
/// Hörmann's PTRS constants (`mean >= 10`) once at construction. Below a mean
/// of 1e-4 it counts arrivals, and from 1e4 on PTRS draws 53-bit uniforms
/// whatever `P` is, as poisson() does. Every draw is `const`, thread-safe, and
/// bit-identical to `poisson(g, mean, P)`.
template <Precision P = Precision::Bits32>
class Poisson {
   public:
    using result_type = std::int64_t;
    static constexpr Precision precision = P;

    /// Construct and validate `mean` in `[0, kMaxPoissonMean]`. Throws
    /// `std::invalid_argument` for a negative, non-finite, or larger mean.
    explicit Poisson(double mean) : Poisson{UncheckedTag{}, validated_mean(mean)} {}

    /// Non-throwing monadic factory validating `mean` in `[0, kMaxPoissonMean]`.
    [[nodiscard]] static std::expected<Poisson, DistributionError> create(double mean) noexcept {
        if (std::isnan(mean) || mean < 0.0 || mean > kMaxPoissonMean) {
            return std::unexpected{DistributionError::InvalidMean};
        }
        return Poisson{UncheckedTag{}, mean};
    }

    [[nodiscard]] constexpr double mean() const noexcept { return mean_; }

    /// Draw one exact Poisson count from any `FullWordGenerator`.
    template <FullWordGenerator G>
    [[nodiscard]] std::int64_t operator()(G& g) const noexcept(noexcept(g())) {
        if (mean_ == 0.0) {
            return 0;
        }
        if (mean_ < detail::kArrivalsBelowMean) {
            return detail::poisson_arrivals(g, mean_, P);
        }
        if (mean_ < detail::kPoissonPtrsThreshold) {
            return draw_multiplication(g);
        }
        if (mean_ >= detail::kBits53FromMean) {
            return draw_ptrs<Precision::Bits53>(g);
        }
        return draw_ptrs<P>(g);
    }

    /// Draw one Poisson count purely from an immutable `PhiloxStream`.
    [[nodiscard]] std::int64_t from(PhiloxStream s) const noexcept {
        PhiloxRng rng{s};
        return (*this)(rng);
    }

    [[nodiscard]] friend constexpr bool operator==(Poisson const&,
                                                   Poisson const&) noexcept = default;

   private:
    struct UncheckedTag {};

    static double validated_mean(double mean) {
        if (std::isnan(mean) || mean < 0.0 || mean > kMaxPoissonMean) {
            throw std::invalid_argument(
                "SHiP::random::poisson: the mean must be finite and in [0, 1e15].");
        }
        return mean;
    }

    Poisson(UncheckedTag /*tag*/, double mean) noexcept : mean_{mean} {
        if (mean_ > 0.0 && mean_ < detail::kPoissonPtrsThreshold) {
            threshold_ = std::exp(-mean_);
        } else if (mean_ >= detail::kPoissonPtrsThreshold) {
            b_ = std::fma(2.53, std::sqrt(mean_), 0.931);
            a_ = std::fma(0.02483, b_, -0.059);
            log_inv_alpha_ = std::log(1.1239 + (1.1328 / (b_ - 3.4)));
            v_r_ = 0.9277 - (3.6224 / (b_ - 2.0));
        }
    }

    template <FullWordGenerator G>
    [[nodiscard]] std::int64_t draw_multiplication(G& g) const noexcept(noexcept(g())) {
        std::int64_t count = 0;
        double product = uniform<P>(g);
        while (product > threshold_) {
            ++count;
            product *= uniform<P>(g);
        }
        return count;
    }

    template <Precision Q, FullWordGenerator G>
    [[nodiscard]] std::int64_t draw_ptrs(G& g) const noexcept(noexcept(g())) {
        // Candidates above this are not integers a double holds exactly. Their
        // probability is below 1e-300 for every allowed mean, so they are
        // rejected rather than tested.
        constexpr double kMaxCount = 9.0e15;

        while (true) {
            double const u = uniform<Q>(g) - 0.5;
            double const v = uniform<Q>(g);
            double const us = 0.5 - std::abs(u);
            if (us == 0.0) {
                continue;  // u = -0.5 maps to -infinity; skip the division by zero
            }
            double const candidate = std::floor(std::fma((2.0 * a_ / us) + b_, u, mean_ + 0.43));
            // Never NaN: us > 0, so every term above is finite.
            if (candidate < 0.0 || candidate > kMaxCount) {
                continue;
            }
            auto const k = static_cast<std::int64_t>(candidate);
            if (us >= 0.07 && v <= v_r_) {
                return k;  // squeeze: accepted without a log
            }
            if (us < 0.013 && v > us) {
                continue;
            }
            // log(v) is -inf for v = 0, which always accepts.
            double const lhs = std::log(v) + log_inv_alpha_ - std::log((a_ / (us * us)) + b_);
            double const rhs = detail::log_poisson_probability(k, mean_);
            if (lhs <= rhs) {
                return k;
            }
        }
    }

    double mean_ = 0.0;
    double threshold_ = 0.0;  // exp(-mean) when 0 < mean < 10
    double b_ = 0.0;          // PTRS constants when mean >= 10
    double a_ = 0.0;
    double log_inv_alpha_ = 0.0;
    double v_r_ = 0.0;
};

Poisson(double) -> Poisson<Precision::Bits32>;

/// 53-bit exact Poisson distribution.
using Poisson53 = Poisson<Precision::Bits53>;

/// Poisson deviate with the given mean, drawn from the Poisson distribution
/// itself rather than an approximation to it, for every mean in
/// `[0, kMaxPoissonMean]`. Throws `std::invalid_argument` outside that range.
///
/// `g` is a generator whose words fill 32 or 64 bits (FullWordGenerator):
/// PhiloxRng, std::mt19937, std::mt19937_64 and the like, but not
/// std::minstd_rand or the ranlux engines. The uniforms come from
/// uniform(g, precision), so the same words give the same counts with every
/// standard library.
///
/// Below a mean of 1e-4 it counts the arrivals of a Poisson process in a
/// window of length `mean`, deciding whether there is one by comparing a
/// uniform's digits with those of 1 - exp(-mean), one word at a time, so
/// P(k ≥ 1) is exact down to the smallest positive mean. From 1e-4 to 10 it
/// multiplies uniforms until their product falls to exp(-mean), one draw per
/// count plus one. From 10 on it uses Hörmann's transformed rejection with
/// squeeze (PTRS; W. Hörmann, "The transformed rejection method for generating
/// Poisson random variables", Insurance: Mathematics and Economics 12 (1993)
/// 39), which takes about 2.5 draws whatever the mean.
///
/// The resolution of the uniforms is what limits how exact the draws are.
/// With Precision::Bits32 it moves no count within 4σ of the mean (nor
/// P(k ≥ 1) or P(k ≥ 2) at small means) by more than 5e-6 of its
/// probability, and with Bits53 by more than 1e-6. To keep that true,
/// poisson() draws 53-bit uniforms from a mean of 1e4 on whatever `precision`
/// says, because on a 2^-32 grid PTRS would cover the counts unevenly (by 40%
/// at 3σ for a mean of 1e15). Below 1e-4 it counts arrivals because multiplied
/// 32-bit uniforms would give too few non-zero counts (7% too few at 1e-9,
/// none below 2^-32).
///
/// The algorithms go through std::exp or std::log, so a different maths
/// library could in principle return a neighbouring count, when a comparison
/// falls within the last bit.
///
/// For repeated draws at the same mean, prefer constructing `Poisson{mean}`
/// once to avoid recomputing the setup constants on each call.
template <FullWordGenerator G>
[[nodiscard]] std::int64_t poisson(G& g, double mean, Precision precision = Precision::Bits32) {
    if (precision == Precision::Bits53) {
        return Poisson<Precision::Bits53>{mean}(g);
    }
    return Poisson<Precision::Bits32>{mean}(g);
}

}  // namespace SHiP::random
