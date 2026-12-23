// SPDX-FileCopyrightText: 2026 CERN for the benefit of the SHiP Collaboration
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/// @file
/// @brief Slim stateful UniformRandomBitGenerator cursor over a `PhiloxStream`.
///
/// Use `PhiloxStream` and `views::*` / `fill()` for stateless, thread-safe,
/// random-access generation. Use `PhiloxRng` when an interface expects a
/// mutable `std::uniform_random_bit_generator` (such as `std::ranges::shuffle`,
/// `std::sample`, `<random>` distributions, or sequential draws via
/// `dist(rng)` / `rng.draw(dist)`).

#pragma once

#include <SHiP/random/precision.hpp>
#include <SHiP/random/stream.hpp>
#include <cassert>
#include <concepts>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>

namespace SHiP::random {

/// Stateful 32-bit UniformRandomBitGenerator cursor advancing sequentially
/// through a `PhiloxStream`'s 4-word Philox blocks.
///
/// Satisfies `std::uniform_random_bit_generator` and `FullWordGenerator`.
/// Not thread-safe to mutate concurrently; pass independent `PhiloxStream`s (e.g.
/// from `views::split` or `PhiloxStream::fold_in`) to construct one cursor per thread
/// or task.
class PhiloxRng {
   public:
    using result_type = std::uint32_t;

    /// Construct a cursor starting at word 0 of `stream`.
    constexpr explicit PhiloxRng(PhiloxStream stream) noexcept : stream_{stream} {}

    /// Construct a cursor starting at word 0 of `PhiloxStream{seed, key_hi, substream}`.
    constexpr explicit PhiloxRng(std::uint32_t seed, std::uint32_t key_hi = kDefaultKeyHi,
                                 std::uint64_t substream = 0) noexcept
        : stream_{seed, key_hi, substream} {}

    static constexpr result_type min() noexcept { return std::numeric_limits<result_type>::min(); }
    static constexpr result_type max() noexcept { return std::numeric_limits<result_type>::max(); }

    /// Return the next raw 32-bit Philox word from the stream.
    [[nodiscard]] result_type operator()() noexcept {
        if (idx_ >= buf_.size()) {
            refill();
        }
        return std::span<std::uint32_t const, 4>{buf_}[idx_++];
    }

    /// Underlying immutable stream.
    [[nodiscard]] constexpr PhiloxStream stream() const noexcept { return stream_; }

    /// Number of 32-bit words consumed (or discarded) so far.
    /// Precondition: total words drawn/discarded on one stream is `< 2^34`
    /// (32-bit block counter).
    [[nodiscard]] constexpr std::uint64_t position() const noexcept {
        // block_ is the next block to evaluate, so it wraps to 0 while the last
        // block is being read. The mask undoes that wrap.
        constexpr std::uint64_t kPeriodMask = (1ULL << 34U) - 1ULL;
        return ((static_cast<std::uint64_t>(block_) * 4ULL) -
                static_cast<std::uint64_t>(4U - idx_)) &
               kPeriodMask;
    }

    /// Advance the cursor by `n` 32-bit words in O(1) time.
    /// Precondition: `position() + n < 2^34` (32-bit block counter).
    void discard(std::uint64_t n) noexcept {
        if (n == 0ULL) {
            return;
        }
        auto const remaining = static_cast<std::uint64_t>(4U - idx_);
        if (n <= remaining) {
            idx_ += static_cast<std::uint8_t>(n);
            return;
        }
        std::uint64_t const target = position() + n;
        assert((target >> 2U) <= 0xFFFFFFFFULL);
        auto const target_block = static_cast<std::uint32_t>(target >> 2U);
        auto const target_lane = static_cast<std::uint8_t>(target & 3ULL);
        if (target_lane == 0U) {
            block_ = target_block;
            idx_ = 4U;
        } else {
            buf_ = stream_.block(target_block);
            block_ = target_block + 1U;
            idx_ = target_lane;
        }
    }

    /// Draw a deviate from any distribution callable with `PhiloxRng&` (both
    /// immutable `SHiP::random` distributions and stateful `<random>`
    /// distributions).
    template <typename Dist>
        requires std::invocable<Dist, PhiloxRng&>
    [[nodiscard]] decltype(auto) draw(Dist&& dist) {
        return std::forward<Dist>(dist)(*this);
    }

    /// Two cursors are equal iff they refer to the same stream and word position.
    [[nodiscard]] friend constexpr bool operator==(PhiloxRng const& lhs,
                                                   PhiloxRng const& rhs) noexcept {
        return lhs.stream_ == rhs.stream_ && lhs.position() == rhs.position();
    }

   private:
    void refill() noexcept {
        buf_ = stream_.block(block_++);
        idx_ = 0U;
    }

    PhiloxStream stream_;
    Block buf_{};
    std::uint32_t block_ = 0U;
    std::uint8_t idx_ = 4U;
};

}  // namespace SHiP::random
