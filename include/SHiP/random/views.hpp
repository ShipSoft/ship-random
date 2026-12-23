// SPDX-FileCopyrightText: 2026 CERN for the benefit of the SHiP Collaboration
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/// @file
/// @brief Lazy C++23 random-access views and block-at-a-time bulk `fill()`.
///
/// Every view in `SHiP::random::views` is an immutable, `const`-safe C++23
/// `random_access_range` whose iterators return prvalues. Bounded overloads
/// (passing a count `n`) are additionally `sized_range` and `common_range`.
///
/// `views::words`, `views::uniforms`, `views::uniforms53`, and `views::samples`
/// of a `BlockDistribution` are also `borrowed_range`s, and evaluate each Philox
/// block once when iterated in order. `views::blocks`, `views::split`, and
/// `views::samples` of any other distribution are `std::views::iota` piped into
/// `std::views::transform`, so their iterators must not outlive the view.
///
/// For multi-threaded parallelism, distribute child streams
/// with `views::split()` and call `fill()`, or index `view[i]` / iterate
/// thread-local iterator chunks concurrently.
///
/// Domain semantics:
/// - `views::blocks`, `views::words`, `views::uniforms`, `views::uniforms53`,
///   and `views::samples` / `fill` for `BlockDistribution`s consume the
///   stream's data domain (`domain = 0`, period 2^32 blocks = 2^34 words).
/// - `views::split` uses `stream.fork()` (`domain = 1`; `split(s)[0] == s.fork()`).
/// - `views::samples` / `fill` for non-block `StreamDistribution`s (`GammaWH`,
///   `BetaApprox`, `Poisson`, custom callables) use `stream.sample_base()`
///   (`domain = 4`), keeping them disjoint from both data draws and `split()`.
///   Because each element evaluates at least one full Philox block, sequential
///   `PhiloxRng` cursors avoid wasted words when random access is not needed.

#pragma once

#include <type_traits>

#include <SHiP/random/distributions.hpp>
#include <SHiP/random/philox_rng.hpp>
#include <SHiP/random/stream.hpp>
#include <algorithm>
#include <array>
#include <cassert>
#include <compare>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <utility>

namespace SHiP::random {

namespace detail {

/// Internal `BlockDistribution` exposing raw 32-bit Philox words for `views::words`.
struct RawWord {
    using result_type = std::uint32_t;
    static constexpr std::size_t block_size = 4U;

    [[nodiscard]] static constexpr Block eval_block(Block b) noexcept { return b; }
    [[nodiscard]] static std::uint32_t at(PhiloxStream s, std::uint64_t index) noexcept {
        return s.word(index);
    }
};

/// Internal canonical `[0, 1)` `BlockDistribution` used by
/// `views::uniforms` and `views::uniforms53`.
template <Precision P>
struct UnitUniform {
    using result_type = double;
    static constexpr std::size_t block_size = (P == Precision::Bits53) ? 2U : 4U;

    [[nodiscard]] static constexpr std::array<double, block_size> eval_block(Block b) noexcept {
        if constexpr (P == Precision::Bits53) {
            return to_uniforms53(b);
        } else {
            return to_uniforms(b);
        }
    }

    [[nodiscard]] static double at(PhiloxStream s, std::uint64_t index) noexcept {
        if constexpr (P == Precision::Bits53) {
            return s.uniform53_at(index);
        } else {
            return s.uniform_at(index);
        }
    }
};

/// Lightweight copyable/default-initialisable box (mirrors C++23's
/// exposition-only `copyable-box`) so that `BlockSampleView` iterators stay
/// `std::random_access_iterator`s for distributions that cannot be default
/// constructed or assigned.
template <std::copy_constructible T>
class CopyableBox {
   public:
    constexpr CopyableBox() noexcept = default;
    constexpr explicit CopyableBox(T value) noexcept(std::is_nothrow_move_constructible_v<T>)
        : value_{std::move(value)} {}
    constexpr CopyableBox(CopyableBox const&) = default;
    constexpr CopyableBox(CopyableBox&&) noexcept(std::is_nothrow_move_constructible_v<T>) =
        default;

    constexpr CopyableBox& operator=(CopyableBox const& other) {
        if (this != &other) {
            if (other.value_.has_value()) {
                value_.emplace(*other.value_);
            } else {
                value_.reset();
            }
        }
        return *this;
    }

    constexpr CopyableBox& operator=(CopyableBox&& other) noexcept(
        std::is_nothrow_move_constructible_v<T>) {
        if (this != &other) {
            if (other.value_.has_value()) {
                value_.emplace(std::move(*other.value_));
            } else {
                value_.reset();
            }
        }
        return *this;
    }

    ~CopyableBox() = default;

    [[nodiscard]] constexpr T const& operator*() const {
        if (!value_.has_value()) {
            throw std::bad_optional_access{};
        }
        return *value_;
    }

   private:
    std::optional<T> value_{};
};

/// Block-caching random-access view for `BlockDistribution` (`RawWord`,
/// `UnitUniform`, `Uniform`, `Gaussian`, ...).
///
/// The view itself holds no mutable state. Each iterator maintains its own
/// non-`mutable` block cache eagerly synced on iterator construction and
/// movement (`begin()`, `++`, `--`, `+=`, `-=`), so `operator*() const` is
/// branchless and `mutable`-free and sequential/chunked traversal invokes
/// Philox only once per `block_size` elements. Direct indexing `view[i]`
/// evaluates the distribution's `at(stream, i)` in O(1) without constructing an iterator.
template <BlockDistribution Dist, bool Bounded>
class BlockSampleView : public std::ranges::view_interface<BlockSampleView<Dist, Bounded>> {
   public:
    using value_type = Dist::result_type;
    static constexpr std::size_t kBlock = Dist::block_size;
    /// Number of elements in one stream (2^32 blocks).
    static constexpr std::uint64_t kDomainEnd = (1ULL << 32U) * kBlock;
    /// Whether handing out an iterator cannot throw: it takes a copy of the
    /// distribution and moves it into place (and on return).
    static constexpr bool kNothrowHandOut =
        std::is_nothrow_copy_constructible_v<Dist> && std::is_nothrow_move_constructible_v<Dist>;

    class Iterator {
       public:
        using iterator_concept = std::random_access_iterator_tag;
        using iterator_category = std::input_iterator_tag;
        using value_type = Dist::result_type;
        using difference_type = std::ptrdiff_t;

        constexpr Iterator() noexcept = default;

        Iterator(PhiloxStream stream, CopyableBox<Dist> dist, std::uint64_t index,
                 std::uint64_t limit) noexcept(std::is_nothrow_move_constructible_v<Dist>)
            : stream_{stream}, dist_{std::move(dist)}, index_{index}, limit_{limit} {
            sync_cache();
        }

        [[nodiscard]] constexpr value_type operator*() const noexcept {
            return std::span<value_type const, kBlock>{
                cache_}[static_cast<std::size_t>(index_ % kBlock)];
        }

        [[nodiscard]] value_type operator[](difference_type n) const noexcept {
            auto const target =
                static_cast<std::uint64_t>(static_cast<difference_type>(index_) + n);
            if (has_cache_ && (target / kBlock) == cached_block_) {
                return std::span<value_type const, kBlock>{
                    cache_}[static_cast<std::size_t>(target % kBlock)];
            }
            return (*dist_).at(stream_, target);
        }

        Iterator& operator++() noexcept {
            ++index_;
            if ((index_ % kBlock) == 0ULL) {
                sync_cache();
            }
            return *this;
        }
        Iterator operator++(int) noexcept(kNothrowHandOut) {
            Iterator copy = *this;
            ++(*this);
            return copy;
        }
        Iterator& operator--() noexcept {
            --index_;
            sync_cache();
            return *this;
        }
        Iterator operator--(int) noexcept(kNothrowHandOut) {
            Iterator copy = *this;
            --(*this);
            return copy;
        }
        Iterator& operator+=(difference_type n) noexcept {
            index_ = static_cast<std::uint64_t>(static_cast<difference_type>(index_) + n);
            sync_cache();
            return *this;
        }
        Iterator& operator-=(difference_type n) noexcept { return *this += -n; }

        [[nodiscard]] friend Iterator operator+(Iterator it,
                                                difference_type n) noexcept(kNothrowHandOut) {
            it += n;
            return it;
        }
        [[nodiscard]] friend Iterator operator+(difference_type n,
                                                Iterator it) noexcept(kNothrowHandOut) {
            it += n;
            return it;
        }
        [[nodiscard]] friend Iterator operator-(Iterator it,
                                                difference_type n) noexcept(kNothrowHandOut) {
            it -= n;
            return it;
        }
        [[nodiscard]] friend constexpr difference_type operator-(Iterator const& lhs,
                                                                 Iterator const& rhs) noexcept {
            return static_cast<difference_type>(lhs.index_) -
                   static_cast<difference_type>(rhs.index_);
        }
        [[nodiscard]] friend constexpr bool operator==(Iterator const& lhs,
                                                       Iterator const& rhs) noexcept {
            return lhs.index_ == rhs.index_;
        }
        [[nodiscard]] friend constexpr auto operator<=>(Iterator const& lhs,
                                                        Iterator const& rhs) noexcept {
            return lhs.index_ <=> rhs.index_;
        }

       private:
        void sync_cache() noexcept {
            // One past the last block of the stream is a valid position, but
            // there is no block there to evaluate.
            if (index_ >= limit_ || index_ == kDomainEnd) {
                has_cache_ = false;
                return;
            }
            assert((index_ / kBlock) <= 0xFFFFFFFFULL);
            auto const blk = static_cast<std::uint32_t>(index_ / kBlock);
            if (!has_cache_ || blk != cached_block_) {
                cache_ = (*dist_).eval_block(stream_.block(blk));
                cached_block_ = blk;
                has_cache_ = true;
            }
        }

        PhiloxStream stream_{0U};
        CopyableBox<Dist> dist_{};
        std::array<value_type, kBlock> cache_{};
        std::uint64_t index_ = 0ULL;
        std::uint64_t limit_ = std::numeric_limits<std::uint64_t>::max();
        std::uint32_t cached_block_ = 0U;
        bool has_cache_ = false;
    };

    constexpr BlockSampleView() noexcept = default;

    constexpr BlockSampleView(PhiloxStream stream,
                              Dist dist) noexcept(std::is_nothrow_move_constructible_v<Dist>)
        requires(!Bounded)
        : stream_{stream}, dist_{std::move(dist)} {}

    constexpr BlockSampleView(PhiloxStream stream, Dist dist, std::uint64_t count) noexcept(
        std::is_nothrow_move_constructible_v<Dist>)
        requires Bounded
        : stream_{stream}, dist_{std::move(dist)}, count_{count} {}

    [[nodiscard]] Iterator begin() const noexcept(kNothrowHandOut) {
        std::uint64_t const limit = Bounded ? count_ : std::numeric_limits<std::uint64_t>::max();
        return Iterator{stream_, dist_, 0ULL, limit};
    }

    [[nodiscard]] auto end() const noexcept(kNothrowHandOut) {
        if constexpr (Bounded) {
            return Iterator{stream_, dist_, count_, count_};
        } else {
            return std::unreachable_sentinel;
        }
    }

    [[nodiscard]] constexpr std::uint64_t size() const noexcept
        requires Bounded
    {
        return count_;
    }

    [[nodiscard]] value_type operator[](std::ptrdiff_t index) const noexcept {
        return (*dist_).at(stream_, static_cast<std::uint64_t>(index));
    }

   private:
    PhiloxStream stream_{0U};
    CopyableBox<Dist> dist_{};
    std::uint64_t count_ = 0ULL;
};

struct BlockFn {
    PhiloxStream stream{0U};

    [[nodiscard]] Block operator()(std::uint64_t block_index) const noexcept {
        assert(block_index <= 0xFFFFFFFFULL);
        return stream.block(static_cast<std::uint32_t>(block_index));
    }
};

struct SplitFn {
    PhiloxStream base{0U};

    [[nodiscard]] constexpr PhiloxStream operator()(std::uint64_t child_index) const noexcept {
        return base.with_substream(child_index);
    }
};

template <StreamDistribution Dist>
struct ChildSampleFn {
    PhiloxStream base{0U};
    Dist dist;

    [[nodiscard]] auto operator()(std::uint64_t index) const {
        PhiloxRng rng{base.with_substream(index)};
        return dist(rng);
    }
};

/// Unbounded lazy view of `fn(0), fn(1), ...`.
template <typename Fn>
[[nodiscard]] constexpr auto indexed(Fn fn) {
    return std::views::iota(std::uint64_t{0}) | std::views::transform(std::move(fn));
}

/// Sized lazy view of `fn(0), ..., fn(count - 1)`.
template <typename Fn>
[[nodiscard]] constexpr auto indexed(Fn fn, std::uint64_t count) {
    return std::views::iota(std::uint64_t{0}, count) | std::views::transform(std::move(fn));
}

}  // namespace detail

/// Lazy, immutable C++23 views over `PhiloxStream`s.
namespace views {

/// Unbounded random-access view of 4-word Philox blocks from `stream`.
[[nodiscard]] constexpr auto blocks(PhiloxStream stream) noexcept {
    return detail::indexed(detail::BlockFn{stream});
}

/// Sized, common random-access view of `count` 4-word Philox blocks from `stream`.
[[nodiscard]] constexpr auto blocks(PhiloxStream stream, std::uint64_t count) noexcept {
    return detail::indexed(detail::BlockFn{stream}, count);
}

/// Unbounded random-access view of independent child streams derived via one
/// `stream.fork()` call (0 Philox calls per child). Prefix-stable: element `i`
/// does not depend on how many children are requested.
[[nodiscard]] inline auto split(PhiloxStream stream) noexcept {
    return detail::indexed(detail::SplitFn{stream.fork()});
}

/// Sized, common random-access view of `count` independent child streams.
[[nodiscard]] inline auto split(PhiloxStream stream, std::uint64_t count) noexcept {
    return detail::indexed(detail::SplitFn{stream.fork()}, count);
}

/// Unbounded random-access view of raw 32-bit words from `stream`.
[[nodiscard]] constexpr auto words(PhiloxStream stream) noexcept {
    return detail::BlockSampleView<detail::RawWord, false>{stream, detail::RawWord{}};
}

/// Sized, common random-access view of `count` raw 32-bit words from `stream`.
[[nodiscard]] constexpr auto words(PhiloxStream stream, std::uint64_t count) noexcept {
    return detail::BlockSampleView<detail::RawWord, true>{stream, detail::RawWord{}, count};
}

/// Unbounded random-access view of deviates from a `BlockDistribution`.
template <BlockDistribution Dist>
[[nodiscard]] constexpr auto samples(PhiloxStream stream, Dist dist) noexcept(
    std::is_nothrow_move_constructible_v<Dist>) {
    return detail::BlockSampleView<Dist, false>{stream, std::move(dist)};
}

/// Sized, common random-access view of `count` deviates from a `BlockDistribution`.
template <BlockDistribution Dist>
[[nodiscard]] constexpr auto samples(PhiloxStream stream, Dist dist, std::uint64_t count) noexcept(
    std::is_nothrow_move_constructible_v<Dist>) {
    return detail::BlockSampleView<Dist, true>{stream, std::move(dist), count};
}

/// Unbounded random-access view of deviates from any `StreamDistribution`
/// (`GammaWH`, `BetaApprox`, `Poisson`, or custom callable), using one
/// independent child stream per index via `stream.sample_base()` (domain 4,
/// disjoint from `views::split`).
template <StreamDistribution Dist>
    requires(!BlockDistribution<Dist>)
[[nodiscard]] inline auto samples(PhiloxStream stream, Dist dist) {
    return detail::indexed(detail::ChildSampleFn<Dist>{stream.sample_base(), std::move(dist)});
}

/// Sized, common random-access view of `count` deviates from any
/// `StreamDistribution`, using one independent child stream per index via
/// `stream.sample_base()` (domain 4, disjoint from `views::split`).
template <StreamDistribution Dist>
    requires(!BlockDistribution<Dist>)
[[nodiscard]] inline auto samples(PhiloxStream stream, Dist dist, std::uint64_t count) {
    return detail::indexed(detail::ChildSampleFn<Dist>{stream.sample_base(), std::move(dist)},
                           count);
}

/// Unbounded random-access view of 32-bit uniforms in `[0, 1)`.
[[nodiscard]] constexpr auto uniforms(PhiloxStream stream) noexcept {
    return samples(stream, detail::UnitUniform<Precision::Bits32>{});
}

/// Sized, common random-access view of `count` 32-bit uniforms in `[0, 1)`.
[[nodiscard]] constexpr auto uniforms(PhiloxStream stream, std::uint64_t count) noexcept {
    return samples(stream, detail::UnitUniform<Precision::Bits32>{}, count);
}

/// Unbounded random-access view of 53-bit uniforms in `[0, 1)`.
[[nodiscard]] constexpr auto uniforms53(PhiloxStream stream) noexcept {
    return samples(stream, detail::UnitUniform<Precision::Bits53>{});
}

/// Sized, common random-access view of `count` 53-bit uniforms in `[0, 1)`.
[[nodiscard]] constexpr auto uniforms53(PhiloxStream stream, std::uint64_t count) noexcept {
    return samples(stream, detail::UnitUniform<Precision::Bits53>{}, count);
}

}  // namespace views

/// Fill a contiguous buffer with raw 32-bit words from `stream` in a full-block
/// loop with a single tail (bit-identical to `views::words(stream, out.size())`).
inline void fill(std::span<std::uint32_t> out, PhiloxStream stream) noexcept {
    constexpr std::size_t kBlock = 4U;
    std::size_t const full_blocks = out.size() / kBlock;
    std::size_t const rem = out.size() % kBlock;
    assert(full_blocks + static_cast<std::size_t>(rem > 0U) <= (1ULL << 32U));
    for (std::size_t b = 0U; b < full_blocks; ++b) {
        auto const vals = stream.block(static_cast<std::uint32_t>(b));
        std::ranges::copy(vals, out.begin() + static_cast<std::ptrdiff_t>(b * kBlock));
    }
    if (rem > 0U) {
        auto const vals = stream.block(static_cast<std::uint32_t>(full_blocks));
        std::ranges::copy_n(vals.begin(), static_cast<std::ptrdiff_t>(rem),
                            out.begin() + static_cast<std::ptrdiff_t>(full_blocks * kBlock));
    }
}

/// Fill a contiguous buffer with deviates from a `BlockDistribution`
/// (`Uniform`, `Uniform53`, `Gaussian`, `Gaussian53`) in a full-block loop
/// with a single tail (bit-identical to `views::samples(stream, dist, out.size())`).
template <BlockDistribution Dist>
void fill(std::span<typename Dist::result_type> out, PhiloxStream stream,
          Dist const& dist) noexcept {
    constexpr std::size_t kBlock = Dist::block_size;
    std::size_t const full_blocks = out.size() / kBlock;
    std::size_t const rem = out.size() % kBlock;
    assert(full_blocks + static_cast<std::size_t>(rem > 0U) <= (1ULL << 32U));
    for (std::size_t b = 0U; b < full_blocks; ++b) {
        auto const vals = dist.eval_block(stream.block(static_cast<std::uint32_t>(b)));
        std::ranges::copy(vals, out.begin() + static_cast<std::ptrdiff_t>(b * kBlock));
    }
    if (rem > 0U) {
        auto const vals = dist.eval_block(stream.block(static_cast<std::uint32_t>(full_blocks)));
        std::ranges::copy_n(vals.begin(), static_cast<std::ptrdiff_t>(rem),
                            out.begin() + static_cast<std::ptrdiff_t>(full_blocks * kBlock));
    }
}

/// Fill a contiguous buffer with deviates from any `StreamDistribution`
/// (`GammaWH`, `BetaApprox`, `Poisson`, or custom callable), using one
/// independent child stream per element via `stream.sample_base()` (domain 4,
/// disjoint from `views::split`; bit-identical to
/// `views::samples(stream, dist, out.size())`).
template <StreamDistribution Dist>
    requires(!BlockDistribution<Dist>)
void fill(std::span<std::remove_cvref_t<std::invoke_result_t<Dist const&, PhiloxRng&>>> out,
          PhiloxStream stream, Dist const& dist) {
    PhiloxStream const base = stream.sample_base();
    for (std::size_t i = 0U; i < out.size(); ++i) {
        PhiloxRng rng{base.with_substream(static_cast<std::uint64_t>(i))};
        out[i] = dist(rng);
    }
}

}  // namespace SHiP::random

template <SHiP::random::BlockDistribution Dist, bool Bounded>
inline constexpr bool
    std::ranges::enable_borrowed_range<SHiP::random::detail::BlockSampleView<Dist, Bounded>> = true;
