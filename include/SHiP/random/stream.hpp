// SPDX-FileCopyrightText: 2026 CERN for the benefit of the SHiP Collaboration
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/// @file
/// @brief Pure, stateless Philox 4x32 evaluation and immutable random streams.
///
/// Philox 4x32 is a counter-based bijection mapping (counter, key) to four
/// 32-bit words with no mutable state. `PhiloxStream` is a 16-byte immutable value
/// representing a `(seed, key_hi, substream)` coordinate in that counter space:
/// it can be copied freely, shared across threads by value or `const&` without
/// synchronisation, indexed in O(1), and split hierarchically into independent
/// child streams via `fork()` and `fold_in()`.

#pragma once

#include <SHiP/random/uniform.hpp>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <span>

namespace SHiP::random {

/// Four 32-bit words produced by one Philox 4x32 evaluation.
using Block = std::array<std::uint32_t, 4>;

/// 128-bit Philox 4x32 counter: `{block_index, lo(substream), hi(substream), domain}`.
using Counter = std::array<std::uint32_t, 4>;

/// 64-bit Philox 4x32 key: `{seed, key_hi}`.
using Key = std::array<std::uint32_t, 2>;

/// Default high key word used when callers supply only a 32-bit seed.
inline constexpr std::uint32_t kDefaultKeyHi = 0xBEEFCAFEU;

/// Pure stateless Philox 4x32-10 bijection: `(counter, key) -> 4 x uint32_t`.
/// Gives the same words as r123::Philox4x32{}(ctr, key), so code that called
/// Random123 directly can switch to this without changing its output.
///
/// It is defined in src/philox_rng.cpp, the only file that includes Random123,
/// so code that includes this header does not need it. It is not called
/// philox4x32 because Random123 defines a function-like macro of that name,
/// which would break any file that includes both.
[[nodiscard]] Block philox_block(Counter const& ctr, Key const& key) noexcept;

/// Convert a 4-word Philox block into four exact 32-bit uniforms in [0, 1).
[[nodiscard]] constexpr std::array<double, 4> to_uniforms(Block b) noexcept {
    return {to_uniform(b[0]), to_uniform(b[1]), to_uniform(b[2]), to_uniform(b[3])};
}

/// Convert a 4-word Philox block into four 32-bit uniforms in [lo, hi) via std::fma.
[[nodiscard]] constexpr std::array<double, 4> to_uniforms(Block b, double lo, double hi) noexcept {
    double const span = hi - lo;
    return {std::fma(span, to_uniform(b[0]), lo), std::fma(span, to_uniform(b[1]), lo),
            std::fma(span, to_uniform(b[2]), lo), std::fma(span, to_uniform(b[3]), lo)};
}

/// Convert a 4-word Philox block into two exact 53-bit uniforms in [0, 1).
[[nodiscard]] constexpr std::array<double, 2> to_uniforms53(Block b) noexcept {
    return {to_uniform53(b[0], b[1]), to_uniform53(b[2], b[3])};
}

/// Convert a 4-word Philox block into two 53-bit uniforms in [lo, hi) via std::fma.
[[nodiscard]] constexpr std::array<double, 2> to_uniforms53(Block b, double lo,
                                                            double hi) noexcept {
    double const span = hi - lo;
    return {std::fma(span, to_uniform53(b[0], b[1]), lo),
            std::fma(span, to_uniform53(b[2], b[3]), lo)};
}

/// Immutable, thread-safe handle to a Philox 4x32 counter stream.
///
/// Every method is `const` and `noexcept`. Counter word 0 indexes blocks within
/// the stream (up to 2^32 blocks = 2^34 32-bit words per stream; indices wrap
/// modulo 2^32 blocks, so use `views::split()` or `fold_in()` if more words are
/// needed); words 1 and 2 hold the 64-bit substream index; word 3 is a
/// domain-separation tag:
/// - `0`: normal data generation (`block`, `word`, `uniform_at`, `PhiloxRng`,
///        `BlockDistribution` views/fill, and `dist.from(stream)`)
/// - `1`: child-key derivation in `fork()` (used by `views::split`; `fork()`
///        equals `views::split(s)[0]`)
/// - `2`, `3`: two-step key derivation in `fold_in(tag)`
/// - `4`: child-key derivation in `sample_base()` (used by `views::samples`
///        and `fill` for non-block `StreamDistribution`s, keeping them disjoint
///        from `fork()` and `views::split()`)
class PhiloxStream {
   public:
    /// Default-construct stream `{0, kDefaultKeyHi, 0}`.
    constexpr PhiloxStream() noexcept = default;

    /// Construct a stream from `(seed, key_hi, substream)`.
    ///
    /// Use a distinct `key_hi` for each independent generator or detector, and
    /// `substream` for per-event offsets of one seed (avoiding `seed ^ event`,
    /// which collides across seeds).
    constexpr explicit PhiloxStream(std::uint32_t seed, std::uint32_t key_hi = kDefaultKeyHi,
                                    std::uint64_t substream = 0) noexcept
        : key_{seed, key_hi}, substream_{substream} {}

    /// Construct a stream directly from a 64-bit Philox key and substream.
    constexpr explicit PhiloxStream(Key key, std::uint64_t substream = 0) noexcept
        : key_{key}, substream_{substream} {}

    [[nodiscard]] constexpr std::uint32_t seed() const noexcept { return key_[0]; }
    [[nodiscard]] constexpr std::uint32_t key_hi() const noexcept { return key_[1]; }
    [[nodiscard]] constexpr Key key() const noexcept { return key_; }
    [[nodiscard]] constexpr std::uint64_t substream() const noexcept { return substream_; }

    /// Return a sibling stream sharing the same key with a different 64-bit
    /// substream index (0 Philox evaluations).
    [[nodiscard]] constexpr PhiloxStream with_substream(std::uint64_t id) const noexcept {
        return PhiloxStream{key_, id};
    }

    /// Derive a fresh child base stream whose substreams `0, 1, 2, ...` are
    /// independent of `*this` and of each other (1 Philox evaluation, domain
    /// tag 1). Equals `views::split(*this)[0]`. Used once by `views::split()`
    /// so each child costs 0 Philox calls.
    [[nodiscard]] PhiloxStream fork() const noexcept {
        auto const out = philox_block(counter(0U, kSplitDomain), key_);
        return PhiloxStream{Key{out[0], out[1]}, 0ULL};
    }

    /// Derive a fresh child base stream for per-element `StreamDistribution`
    /// sampling (`views::samples` / `fill`), using domain tag 4 so its children
    /// are disjoint from both data draws (domain 0) and `fork()`/`views::split`
    /// (domain 1). When drawing two distinct distributions from the same parent
    /// stream, still derive distinct streams with `fold_in(tag)`.
    [[nodiscard]] PhiloxStream sample_base() const noexcept {
        auto const out = philox_block(counter(0U, kSampleDomain), key_);
        return PhiloxStream{Key{out[0], out[1]}, 0ULL};
    }

    /// Purely fold a 64-bit `tag` (e.g. detector ID, track ID, stage tag) into
    /// this stream, returning a child stream with `substream() == 0` that is
    /// statistically independent with overwhelming probability (64-bit derived
    /// keys; birthday bound ~2^32 derived streams). Absorbs all 64 bits of both
    /// `substream()` and `tag` with domain separation from data draws, `fork()`,
    /// and `sample_base()`, and is non-commutative with overwhelming probability.
    [[nodiscard]] PhiloxStream fold_in(std::uint64_t tag) const noexcept {
        auto const b1 = philox_block(counter(0U, kFoldSubstreamDomain), key_);
        Key const k1{b1[0], b1[1]};
        Counter const c2{0U, static_cast<std::uint32_t>(tag),
                         static_cast<std::uint32_t>(tag >> 32U), kFoldTagDomain};
        auto const b2 = philox_block(c2, k1);
        return PhiloxStream{Key{b2[0], b2[1]}, 0ULL};
    }

    /// Evaluate the 4-word Philox block at `block_index`.
    [[nodiscard]] Block block(std::uint32_t block_index) const noexcept {
        return philox_block(counter(block_index, kDataDomain), key_);
    }

    /// Evaluate a single 32-bit word at `word_index` in O(1).
    /// Requires `word_index < 2^34` (32-bit block counter period).
    [[nodiscard]] std::uint32_t word(std::uint64_t word_index) const noexcept {
        assert((word_index >> 2U) <= 0xFFFFFFFFULL);
        auto const b = block(static_cast<std::uint32_t>(word_index >> 2U));
        return std::span<std::uint32_t const, 4>{b}[static_cast<std::size_t>(word_index & 3ULL)];
    }

    /// 32-bit uniform in [0, 1) at `index` in O(1).
    [[nodiscard]] double uniform_at(std::uint64_t index) const noexcept {
        return to_uniform(word(index));
    }

    /// 32-bit uniform in [lo, hi) at `index` in O(1) via std::fma.
    [[nodiscard]] double uniform_at(std::uint64_t index, double lo, double hi) const noexcept {
        return to_uniform(word(index), lo, hi);
    }

    /// 53-bit uniform in [0, 1) at `index` in O(1) (two words per draw).
    /// Requires `index < 2^33` (32-bit block counter period).
    [[nodiscard]] double uniform53_at(std::uint64_t index) const noexcept {
        assert((index >> 1U) <= 0xFFFFFFFFULL);
        auto const b = block(static_cast<std::uint32_t>(index >> 1U));
        return (index & 1ULL) == 0ULL ? to_uniform53(b[0], b[1]) : to_uniform53(b[2], b[3]);
    }

    /// 53-bit uniform in [lo, hi) at `index` in O(1) via std::fma.
    /// Requires `index < 2^33` (32-bit block counter period).
    [[nodiscard]] double uniform53_at(std::uint64_t index, double lo, double hi) const noexcept {
        assert((index >> 1U) <= 0xFFFFFFFFULL);
        auto const b = block(static_cast<std::uint32_t>(index >> 1U));
        return (index & 1ULL) == 0ULL ? to_uniform53(b[0], b[1], lo, hi)
                                      : to_uniform53(b[2], b[3], lo, hi);
    }

    /// Four 32-bit uniforms in [0, 1) from one Philox block.
    [[nodiscard]] std::array<double, 4> uniform_block(std::uint32_t block_index) const noexcept {
        return to_uniforms(block(block_index));
    }

    /// Four 32-bit uniforms in [lo, hi) from one Philox block.
    [[nodiscard]] std::array<double, 4> uniform_block(std::uint32_t block_index, double lo,
                                                      double hi) const noexcept {
        return to_uniforms(block(block_index), lo, hi);
    }

    /// Two 53-bit uniforms in [0, 1) from one Philox block.
    [[nodiscard]] std::array<double, 2> uniform53_block(std::uint32_t block_index) const noexcept {
        return to_uniforms53(block(block_index));
    }

    /// Two 53-bit uniforms in [lo, hi) from one Philox block.
    [[nodiscard]] std::array<double, 2> uniform53_block(std::uint32_t block_index, double lo,
                                                        double hi) const noexcept {
        return to_uniforms53(block(block_index), lo, hi);
    }

    [[nodiscard]] friend constexpr bool operator==(PhiloxStream const&,
                                                   PhiloxStream const&) noexcept = default;

   private:
    static constexpr std::uint32_t kDataDomain = 0U;
    static constexpr std::uint32_t kSplitDomain = 1U;
    static constexpr std::uint32_t kFoldSubstreamDomain = 2U;
    static constexpr std::uint32_t kFoldTagDomain = 3U;
    static constexpr std::uint32_t kSampleDomain = 4U;

    [[nodiscard]] constexpr Counter counter(std::uint32_t block_index,
                                            std::uint32_t domain) const noexcept {
        return {block_index, static_cast<std::uint32_t>(substream_),
                static_cast<std::uint32_t>(substream_ >> 32U), domain};
    }

    Key key_{0U, kDefaultKeyHi};
    std::uint64_t substream_ = 0ULL;
};

}  // namespace SHiP::random
