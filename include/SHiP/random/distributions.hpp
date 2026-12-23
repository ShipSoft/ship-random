// SPDX-FileCopyrightText: 2026 CERN for the benefit of the SHiP Collaboration
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/// @file
/// @brief Immutable, thread-safe, precomputed probability distributions.
///
/// Every distribution in this header is an immutable value type whose
/// parameters and derived constants are validated and computed once at
/// construction. All `operator()` overloads are `const`, work with any
/// `FullWordGenerator` (`PhiloxRng`, `std::mt19937`, `std::mt19937_64`, ...),
/// and use `std::fma` for multiply-adds so results stay consistent across
/// architectures and compiler flags.

#pragma once

#include <type_traits>

#include <SHiP/random/philox_rng.hpp>
#include <SHiP/random/stream.hpp>
#include <SHiP/random/uniform.hpp>
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <numbers>
#include <stdexcept>

namespace SHiP::random {

/// A fixed-arity distribution that transforms one 4-word Philox block into
/// `block_size` independent deviates and supports O(1) stateless random access.
/// Default-constructing, copying and moving a `result_type` must not throw:
/// view iterators default-construct their block cache, copy and move it with
/// the iterator, and assign `eval_block()`'s result to it, all in `noexcept`
/// functions.
template <typename D>
concept BlockDistribution = requires(D const& dist, Block b, PhiloxStream s, std::uint64_t idx) {
    typename D::result_type;
    { D::block_size } -> std::convertible_to<std::size_t>;
    requires(D::block_size > 0U);
    requires std::is_nothrow_default_constructible_v<typename D::result_type> &&
                 std::is_nothrow_copy_constructible_v<typename D::result_type> &&
                 std::is_nothrow_copy_assignable_v<typename D::result_type> &&
                 std::is_nothrow_move_constructible_v<typename D::result_type> &&
                 std::is_nothrow_move_assignable_v<typename D::result_type>;
    {
        dist.eval_block(b)
    } noexcept -> std::same_as<std::array<typename D::result_type, D::block_size>>;
    { dist.at(s, idx) } noexcept -> std::same_as<typename D::result_type>;
};

/// Any distribution callable with a `PhiloxRng&` cursor without mutating the
/// distribution itself (satisfied by all immutable distributions including
/// rejection-sampling ones such as `GammaWH`, `BetaApprox`, and `Poisson`).
template <typename D>
concept StreamDistribution = std::invocable<D const&, PhiloxRng&>;

/// Paired Box–Muller transform: maps two independent uniforms `u1`, `u2` in
/// [0, 1) to two independent standard normal deviates `{r cos(θ), r sin(θ)}`.
/// `u1` is flipped to `(0, 1]` so `std::log` is always finite.
[[nodiscard]] inline std::array<double, 2> box_muller_pair(double u1, double u2) noexcept {
    double const r = std::sqrt(-2.0 * std::log(1.0 - u1));
    double const theta = 2.0 * std::numbers::pi * u2;
    return {r * std::cos(theta), r * std::sin(theta)};
}

/// Immutable uniform distribution on `[lo, hi)` with compile-time precision `P`.
///
/// Note: for extreme `[lo, hi)` where `|lo| >> hi - lo`, IEEE-754 rounding in
/// `std::fma(hi - lo, u, lo)` can round the largest `u` to `hi`.
template <Precision P = Precision::Bits32>
class Uniform {
   public:
    using result_type = double;
    static constexpr Precision precision = P;
    static constexpr std::size_t block_size = (P == Precision::Bits53) ? 2U : 4U;

    /// Construct the canonical uniform distribution on `[0, 1)`.
    constexpr Uniform() noexcept = default;

    /// Construct a uniform distribution on `[lo, hi)` (precomputes `hi - lo`).
    constexpr explicit Uniform(double lo, double hi) noexcept : lo_{lo}, hi_{hi}, span_{hi - lo} {}

    /// Fallible factory checking that `lo`, `hi`, and `hi - lo` are finite and `lo <= hi`.
    [[nodiscard]] static std::expected<Uniform, DistributionError> create(double lo,
                                                                          double hi) noexcept {
        if (!std::isfinite(lo) || !std::isfinite(hi) || !(lo <= hi) || !std::isfinite(hi - lo)) {
            return std::unexpected{DistributionError::InvalidBounds};
        }
        return Uniform{lo, hi};
    }

    [[nodiscard]] constexpr double lo() const noexcept { return lo_; }
    [[nodiscard]] constexpr double hi() const noexcept { return hi_; }
    [[nodiscard]] constexpr double span() const noexcept { return span_; }

    /// Draw one uniform deviate from any `FullWordGenerator`.
    template <FullWordGenerator G>
    [[nodiscard]] double operator()(G& g) const noexcept(noexcept(g())) {
        double const u = uniform<P>(g);
        if (lo_ == 0.0 && span_ == 1.0) {
            return u;
        }
        return std::fma(span_, u, lo_);
    }

    /// Transform one 4-word Philox block into `block_size` uniform deviates.
    [[nodiscard]] std::array<double, block_size> eval_block(Block b) const noexcept {
        if (lo_ == 0.0 && span_ == 1.0) {
            if constexpr (P == Precision::Bits53) {
                return to_uniforms53(b);
            } else {
                return to_uniforms(b);
            }
        }
        if constexpr (P == Precision::Bits53) {
            return {std::fma(span_, to_uniform53(b[0], b[1]), lo_),
                    std::fma(span_, to_uniform53(b[2], b[3]), lo_)};
        } else {
            return {std::fma(span_, to_uniform(b[0]), lo_), std::fma(span_, to_uniform(b[1]), lo_),
                    std::fma(span_, to_uniform(b[2]), lo_), std::fma(span_, to_uniform(b[3]), lo_)};
        }
    }

    /// Stateless O(1) draw at `index` from an immutable `PhiloxStream`.
    [[nodiscard]] double at(PhiloxStream s, std::uint64_t index) const noexcept {
        if constexpr (P == Precision::Bits53) {
            assert((index >> 1U) <= 0xFFFFFFFFULL);
            double const u = s.uniform53_at(index);
            return (lo_ == 0.0 && span_ == 1.0) ? u : std::fma(span_, u, lo_);
        } else {
            assert((index >> 2U) <= 0xFFFFFFFFULL);
            double const u = s.uniform_at(index);
            return (lo_ == 0.0 && span_ == 1.0) ? u : std::fma(span_, u, lo_);
        }
    }

    [[nodiscard]] friend constexpr bool operator==(Uniform const&,
                                                   Uniform const&) noexcept = default;

   private:
    double lo_ = 0.0;
    double hi_ = 1.0;
    double span_ = 1.0;
};

Uniform() -> Uniform<Precision::Bits32>;
Uniform(double, double) -> Uniform<Precision::Bits32>;

/// 53-bit full-double-resolution uniform distribution on `[lo, hi)`.
using Uniform53 = Uniform<Precision::Bits53>;

/// Immutable Gaussian (normal) distribution with compile-time precision `P`.
///
/// Uses paired Box–Muller for `pair()`, `eval_block()`, and `at()`, producing
/// 4 deviates per Philox block at `Bits32` (or 2 at `Bits53`) with no mutable
/// spare-value cache, keeping every method `const` and thread-safe.
template <Precision P = Precision::Bits32>
class Gaussian {
   public:
    using result_type = double;
    static constexpr Precision precision = P;
    static constexpr std::size_t block_size = (P == Precision::Bits53) ? 2U : 4U;

    constexpr explicit Gaussian(double mean = 0.0, double sigma = 1.0) noexcept
        : mean_{mean}, sigma_{sigma} {}

    /// Fallible factory checking that `mean` is finite and `sigma >= 0` is finite.
    [[nodiscard]] static std::expected<Gaussian, DistributionError> create(double mean,
                                                                           double sigma) noexcept {
        if (!std::isfinite(mean)) {
            return std::unexpected{DistributionError::InvalidMean};
        }
        if (!std::isfinite(sigma) || !(sigma >= 0.0)) {
            return std::unexpected{DistributionError::InvalidSigma};
        }
        return Gaussian{mean, sigma};
    }

    [[nodiscard]] constexpr double mean() const noexcept { return mean_; }
    [[nodiscard]] constexpr double sigma() const noexcept { return sigma_; }

    /// Draw two independent Gaussian deviates from one Box–Muller evaluation.
    template <FullWordGenerator G>
    [[nodiscard]] std::array<double, 2> pair(G& g) const noexcept(noexcept(g())) {
        double const u1 = uniform<P>(g);
        double const u2 = uniform<P>(g);
        auto const [z0, z1] = box_muller_pair(u1, u2);
        return {std::fma(sigma_, z0, mean_), std::fma(sigma_, z1, mean_)};
    }

    /// Draw a single Gaussian deviate (stateless cosine branch, no cached spare;
    /// matches 0.4.x rounding).
    template <FullWordGenerator G>
    [[nodiscard]] double operator()(G& g) const noexcept(noexcept(g())) {
        double const u1 = uniform<P>(g);
        double const u2 = uniform<P>(g);
        double const r = std::sqrt(-2.0 * std::log(1.0 - u1));
        return std::fma(sigma_ * r, std::cos(2.0 * std::numbers::pi * u2), mean_);
    }

    /// Transform one 4-word Philox block into `block_size` independent Gaussian
    /// deviates via paired Box–Muller.
    [[nodiscard]] std::array<double, block_size> eval_block(Block b) const noexcept {
        if constexpr (P == Precision::Bits53) {
            auto const [z0, z1] =
                box_muller_pair(to_uniform53(b[0], b[1]), to_uniform53(b[2], b[3]));
            return {std::fma(sigma_, z0, mean_), std::fma(sigma_, z1, mean_)};
        } else {
            auto const [z0, z1] = box_muller_pair(to_uniform(b[0]), to_uniform(b[1]));
            auto const [z2, z3] = box_muller_pair(to_uniform(b[2]), to_uniform(b[3]));
            return {std::fma(sigma_, z0, mean_), std::fma(sigma_, z1, mean_),
                    std::fma(sigma_, z2, mean_), std::fma(sigma_, z3, mean_)};
        }
    }

    /// Stateless O(1) draw at `index` matching `eval_block()` bit-for-bit.
    [[nodiscard]] double at(PhiloxStream s, std::uint64_t index) const noexcept {
        if constexpr (P == Precision::Bits53) {
            assert((index >> 1U) <= 0xFFFFFFFFULL);
            auto const b = s.block(static_cast<std::uint32_t>(index >> 1U));
            auto const [z0, z1] =
                box_muller_pair(to_uniform53(b[0], b[1]), to_uniform53(b[2], b[3]));
            return std::fma(sigma_, (index & 1ULL) == 0ULL ? z0 : z1, mean_);
        } else {
            assert((index >> 2U) <= 0xFFFFFFFFULL);
            auto const b = s.block(static_cast<std::uint32_t>(index >> 2U));
            auto const [z0, z1] = (index & 2ULL) == 0ULL
                                      ? box_muller_pair(to_uniform(b[0]), to_uniform(b[1]))
                                      : box_muller_pair(to_uniform(b[2]), to_uniform(b[3]));
            return std::fma(sigma_, (index & 1ULL) == 0ULL ? z0 : z1, mean_);
        }
    }

    [[nodiscard]] friend constexpr bool operator==(Gaussian const&,
                                                   Gaussian const&) noexcept = default;

   private:
    double mean_;
    double sigma_;
};

Gaussian() -> Gaussian<Precision::Bits32>;
Gaussian(double) -> Gaussian<Precision::Bits32>;
Gaussian(double, double) -> Gaussian<Precision::Bits32>;

/// 53-bit Gaussian distribution (Box–Muller tail extended to ~8.6σ).
using Gaussian53 = Gaussian<Precision::Bits53>;

/// Approximate gamma distribution by the Wilson–Hilferty (1931) cube of a
/// Gaussian, precomputing `a`, `b = 1/(3*sqrt(alpha))`, and `scale * alpha`
/// once at construction. Requires finite `alpha >= 1.0` and `scale >= 0.0` with
/// a finite product.
template <Precision P = Precision::Bits32>
class GammaWH {
   public:
    using result_type = double;
    static constexpr Precision precision = P;

    /// Construct and validate parameters. Throws `std::invalid_argument` if
    /// `alpha < 1`, `scale < 0`, or either parameter or their product is
    /// non-finite.
    explicit GammaWH(double alpha, double scale = 1.0)
        : GammaWH{UncheckedTag{}, validated_alpha(alpha), validated_scale(alpha, scale)} {}

    /// Non-throwing monadic factory validating `alpha >= 1`, `scale >= 0` and
    /// that `scale * alpha` is finite.
    [[nodiscard]] static std::expected<GammaWH, DistributionError> create(
        double alpha, double scale = 1.0) noexcept {
        if (!std::isfinite(alpha) || !(alpha >= 1.0)) {
            return std::unexpected{DistributionError::InvalidAlpha};
        }
        if (!valid_scale(alpha, scale)) {
            return std::unexpected{DistributionError::InvalidScale};
        }
        return GammaWH{UncheckedTag{}, alpha, scale};
    }

    [[nodiscard]] constexpr double alpha() const noexcept { return alpha_; }
    [[nodiscard]] constexpr double scale() const noexcept { return scale_; }

    /// Complete a gamma draw given an initial standard normal `z`, retrying
    /// from `g` only on the rare `x <= 0` rejection tail.
    template <FullWordGenerator G>
    [[nodiscard]] double from_standard_normal(double z, G& g) const noexcept(noexcept(g())) {
        double x = std::fma(b_, z, a_);
        while (x <= 0.0) {
            // Sequence draws explicitly so evaluation order is compiler-independent.
            double const u1 = uniform<P>(g);
            double const u2 = uniform<P>(g);
            auto const [z0, z1] = box_muller_pair(u1, u2);
            x = std::fma(b_, z0, a_);
            if (x <= 0.0) {
                x = std::fma(b_, z1, a_);
            }
        }
        return scale_alpha_ * x * x * x;
    }

    /// Draw one approximate gamma deviate from any `FullWordGenerator`.
    template <FullWordGenerator G>
    [[nodiscard]] double operator()(G& g) const noexcept(noexcept(g())) {
        return from_standard_normal(Gaussian<P>{0.0, 1.0}(g), g);
    }

    /// Draw one deviate purely from an immutable `PhiloxStream`.
    [[nodiscard]] double from(PhiloxStream s) const noexcept {
        PhiloxRng rng{s};
        return (*this)(rng);
    }

    [[nodiscard]] friend constexpr bool operator==(GammaWH const&,
                                                   GammaWH const&) noexcept = default;

   private:
    struct UncheckedTag {};

    static double validated_alpha(double alpha) {
        if (!std::isfinite(alpha) || !(alpha >= 1.0)) {
            throw std::invalid_argument(
                "SHiP::random::GammaWH: alpha must be finite and >= 1. Consider using an exact "
                "gamma distribution for alpha < 1.");
        }
        return alpha;
    }

    /// With `alpha >= 1`, a finite product also means a finite `scale`.
    static bool valid_scale(double alpha, double scale) noexcept {
        return scale >= 0.0 && std::isfinite(scale * alpha);
    }

    static double validated_scale(double alpha, double scale) {
        if (!valid_scale(alpha, scale)) {
            throw std::invalid_argument(
                "SHiP::random::GammaWH: scale must be >= 0, and scale * alpha must be finite.");
        }
        return scale;
    }

    GammaWH(UncheckedTag /*tag*/, double alpha, double scale) noexcept
        : alpha_{alpha},
          scale_{scale},
          a_{1.0 - (1.0 / (9.0 * alpha))},
          b_{1.0 / (3.0 * std::sqrt(alpha))},
          scale_alpha_{scale * alpha} {}

    double alpha_;
    double scale_;
    double a_;
    double b_;
    double scale_alpha_;
};

GammaWH(double) -> GammaWH<Precision::Bits32>;
GammaWH(double, double) -> GammaWH<Precision::Bits32>;

/// 53-bit Wilson–Hilferty approximate gamma distribution.
using GammaWH53 = GammaWH<Precision::Bits53>;

/// Approximate beta distribution built from two precomputed `GammaWH` draws.
/// On the fast path, a single `box_muller_pair` feeds both independent gamma
/// components, halving transcendental evaluations. Requires finite `alpha >= 1`
/// and `zeta >= 1`.
template <Precision P = Precision::Bits32>
class BetaApprox {
   public:
    using result_type = double;
    static constexpr Precision precision = P;

    /// Construct and validate `alpha >= 1` and `zeta >= 1`. Throws
    /// `std::invalid_argument` on invalid parameters.
    BetaApprox(double alpha, double zeta)
        : gx_{validated_param(alpha, "SHiP::random::BetaApprox: alpha must be finite and >= 1."),
              1.0},
          gy_{validated_param(zeta, "SHiP::random::BetaApprox: zeta must be finite and >= 1."),
              1.0},
          alpha_ge_zeta_{alpha >= zeta} {}

    /// Non-throwing monadic factory validating `alpha >= 1` and `zeta >= 1`.
    [[nodiscard]] static std::expected<BetaApprox, DistributionError> create(double alpha,
                                                                             double zeta) noexcept {
        auto gx = GammaWH<P>::create(alpha, 1.0);
        if (!gx) {
            return std::unexpected{DistributionError::InvalidAlpha};
        }
        auto gy = GammaWH<P>::create(zeta, 1.0);
        if (!gy) {
            return std::unexpected{DistributionError::InvalidZeta};
        }
        return BetaApprox{*gx, *gy, alpha >= zeta};
    }

    [[nodiscard]] constexpr double alpha() const noexcept { return gx_.alpha(); }
    [[nodiscard]] constexpr double zeta() const noexcept { return gy_.alpha(); }

    /// Draw one approximate beta deviate from any `FullWordGenerator`.
    template <FullWordGenerator G>
    [[nodiscard]] double operator()(G& g) const noexcept(noexcept(g())) {
        // Sequence draws explicitly so evaluation order is compiler-independent.
        double const u1 = uniform<P>(g);
        double const u2 = uniform<P>(g);
        auto const [z0, z1] = box_muller_pair(u1, u2);
        double const x = gx_.from_standard_normal(z0, g);
        double const y = gy_.from_standard_normal(z1, g);

        if (x == 0.0 && y == 0.0) {
            return alpha_ge_zeta_ ? 1.0 : 0.0;  // both underflowed
        }
        if (x >= y) {
            return 1.0 / (1.0 + (y / x));
        }
        double const r = x / y;
        return r / (1.0 + r);
    }

    /// Draw one deviate purely from an immutable `PhiloxStream`.
    [[nodiscard]] double from(PhiloxStream s) const noexcept {
        PhiloxRng rng{s};
        return (*this)(rng);
    }

    [[nodiscard]] friend constexpr bool operator==(BetaApprox const&,
                                                   BetaApprox const&) noexcept = default;

   private:
    static double validated_param(double value, char const* message) {
        if (!std::isfinite(value) || !(value >= 1.0)) {
            throw std::invalid_argument(message);
        }
        return value;
    }

    BetaApprox(GammaWH<P> gx, GammaWH<P> gy, bool alpha_ge_zeta) noexcept
        : gx_{gx}, gy_{gy}, alpha_ge_zeta_{alpha_ge_zeta} {}

    GammaWH<P> gx_;
    GammaWH<P> gy_;
    bool alpha_ge_zeta_;
};

BetaApprox(double, double) -> BetaApprox<Precision::Bits32>;

/// 53-bit approximate beta distribution.
using BetaApprox53 = BetaApprox<Precision::Bits53>;

}  // namespace SHiP::random
