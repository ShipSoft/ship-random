// SPDX-FileCopyrightText: 2026 CERN for the benefit of the SHiP Collaboration
//
// SPDX-License-Identifier: LGPL-3.0-or-later

// Pins the PhiloxRng cursor, PhiloxStream, and basic distribution sequences.
// Raw 32-bit words, unmixed Uniform / Uniform(lo, hi) / Uniform53, single-draw
// Gaussian, and Poisson match earlier versions bit-for-bit. Deliberate 0.5.0
// stream changes: Uniform53 straddles block boundaries without skipping a lone
// word when mixed with 32-bit draws, Gaussian blocks/views use paired
// Box–Muller, GammaWH uses paired Box–Muller on its rare rejection retries
// (diverging only when both candidates of a retry pair reject), and BetaApprox
// draws both gamma inputs from one Box–Muller pair.

#include <type_traits>

#include <SHiP/random/random.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <print>
#include <random>
#include <ranges>
#include <span>

namespace {

using SHiP::random::FullWordGenerator;
using SHiP::random::Gaussian;
using SHiP::random::PhiloxRng;
using SHiP::random::PhiloxStream;
using SHiP::random::Uniform;
using SHiP::random::Uniform53;

static_assert(std::uniform_random_bit_generator<PhiloxRng>);
static_assert(FullWordGenerator<PhiloxRng>);
static_assert(std::regular<PhiloxStream>);
static_assert(std::is_trivially_copyable_v<PhiloxStream>);
static_assert(sizeof(PhiloxStream) == 16U);
static_assert(sizeof(PhiloxRng) == 40U);

int check(char const* name, std::span<double const> expected, std::invocable auto draw,
          double rel_tol = 0.0) {
    int failures = 0;
    for (auto const [i, want] : std::views::zip(std::views::iota(0uz), expected)) {
        double const got = draw();
        // !(... <= tol), so that a NaN fails the check.
        if (!(std::abs(got - want) <= rel_tol * std::abs(want))) {
            std::println("{}[{}]: got {:a}, expected {:a}", name, i, got, want);
            ++failures;
        }
    }
    return failures;
}

int check_words(char const* name, std::span<std::uint32_t const> expected,
                std::invocable auto draw) {
    int failures = 0;
    for (auto const [i, want] : std::views::zip(std::views::iota(0uz), expected)) {
        std::uint32_t const got = draw();
        if (got != want) {
            std::println("{}[{}]: got {:#010x}, expected {:#010x}", name, i, got, want);
            ++failures;
        }
    }
    return failures;
}

using Words = std::array<std::uint32_t, 4>;

int check_block(char const* name, Words const& ctr, std::array<std::uint32_t, 2> const& key,
                Words const& expected) {
    Words const got = SHiP::random::philox_block(ctr, key);
    if (got == expected) {
        return 0;
    }
    std::println("philox_block {}: got {::08x}, expected {::08x}", name, got, expected);
    return 1;
}

int check_cursor_operations() {
    int failures = 0;
    PhiloxStream const s{12345U, 0xBEEFCAFEU, 7ULL};

    PhiloxRng ref{s};
    std::array<std::uint32_t, 12> expected{};
    for (auto& w : expected) {
        w = ref();
    }

    // discard(0), in-buffer, block-boundary, and cross-block jumps.
    PhiloxRng a{s};
    a.discard(0);
    if (a.position() != 0ULL || a.stream() != s) {
        std::println("discard(0) altered cursor state");
        ++failures;
    }

    if (a() != expected[0] || a.position() != 1ULL) {
        std::println("initial word or position mismatch");
        ++failures;
    }

    a.discard(2);  // stays in block 0, now at lane 3
    if (a.position() != 3ULL || a() != expected[3] || a.position() != 4ULL) {
        std::println("in-buffer discard mismatch");
        ++failures;
    }

    PhiloxRng b{s};
    b.discard(4);  // exact block boundary
    if (b != a || b.position() != 4ULL) {
        std::println("block-boundary discard equality mismatch");
        ++failures;
    }

    b.discard(5);  // crosses into block 2, lane 1 (word index 9)
    if (b.position() != 9ULL || b() != expected[9] || b() != expected[10] || b() != expected[11]) {
        std::println("cross-block discard mismatch");
        ++failures;
    }

    // The block counter wraps while the last block is read; the position must not.
    constexpr std::uint64_t kLastBlock = (1ULL << 34U) - 4ULL;
    PhiloxRng jumped{s};
    jumped.discard(kLastBlock + 1ULL);
    PhiloxRng refilled{s};
    refilled.discard(kLastBlock);
    static_cast<void>(refilled());
    if (jumped.position() != kLastBlock + 1ULL || refilled.position() != kLastBlock + 1ULL ||
        jumped != refilled || jumped() != s.word(kLastBlock + 1ULL)) {
        std::println("position mismatch in the last block");
        ++failures;
    }

    return failures;
}

int check_urbg_interop() {
    int failures = 0;

    // Standard library URBG interop (std::ranges::shuffle and mutable <random> distribution).
    PhiloxRng s1{42U};
    PhiloxRng s2{42U};
    std::array<int, 8> v1{0, 1, 2, 3, 4, 5, 6, 7};
    std::array<int, 8> v2{0, 1, 2, 3, 4, 5, 6, 7};
    std::ranges::shuffle(v1, s1);
    std::ranges::shuffle(v2, s2);
    if (v1 != v2 || s1 != s2) {
        std::println("std::ranges::shuffle was not reproducible");
        ++failures;
    }
    std::uniform_int_distribution<int> die{1, 6};
    int const roll = s1.draw(die);
    if (roll < 1 || roll > 6) {
        std::println("PhiloxRng::draw(std::uniform_int_distribution) out of range: {}", roll);
        ++failures;
    }

    return failures;
}

}  // namespace

int main() {
    int failures = 0;

    // Random123's known-answer vectors for Philox4x32-10 (kat_vectors).
    failures += check_block("zeros", {0, 0, 0, 0}, {0, 0},
                            {0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8});
    failures +=
        check_block("ones", {0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff},
                    {0xffffffff, 0xffffffff}, {0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd});
    failures +=
        check_block("pi", {0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344},
                    {0xa4093822, 0x299f31d0}, {0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1});
    // The shape of aegir's Geant4 seeding: a 64-bit hash in counter words 0
    // and 1, the config seed and a stream constant as the key. Taken from
    // r123::Philox4x32 directly.
    failures += check_block("aegir", {0x89abcdef, 0x01234567, 0, 0}, {20260703, 0x47345EED},
                            {0x586665dd, 0x431bbdc0, 0xf5d96c5b, 0x6e7b45b2});

    PhiloxRng a{12345};
    constexpr Uniform u01{};
    failures += check(
        "Uniform()",
        std::array{0x1.b06708p-1, 0x1.b0f2fep-2, 0x1.54e21b1p-3, 0x1.e21a636cp-1, 0x1.d8841fb8p-3,
                   0x1.35d41p-4, 0x1.df5607a8p-1, 0x1.0e1989f4p-1, 0x1.009ea97p-1},
        [&] { return a.draw(u01); });

    PhiloxRng b{20260703, 0x47345EED, 42};
    constexpr Uniform urange{-2.5, 7.0};
    failures += check("Uniform(-2.5, 7.0)",
                      std::array{0x1.279fad7f6p+2, 0x1.35c950c6p+2, 0x1.02eb6f84p-1,
                                 0x1.f8d30426p+1, 0x1.e438764ap-2},
                      [&] { return b.draw(urange); });

    PhiloxRng c{7, 0xBEEFCAFE, 3};
    constexpr Uniform53 u53{};
    failures += check("Uniform53()",
                      std::array{0x1.ec09a84a2215p-2, 0x1.75b3cbce8cbe7p-1, 0x1.5752b565bc7f7p-1,
                                 0x1.a888b4e9e8bf9p-1, 0x1.3dea405f25c14p-3},
                      [&] { return c.draw(u53); });

    // operator() hands out the raw Philox words; Uniform() above scales these
    // same words by 2^-32. Nine words cross two buffer refills.
    PhiloxRng words{12345};
    failures += check_words(
        "operator()",
        std::array<std::uint32_t, 9>{0xd8338400, 0x6c3cbf80, 0x2a9c4362, 0xf10d31b6, 0x3b1083f7,
                                     0x135d4100, 0xefab03d4, 0x870cc4fa, 0x804f54b8},
        [&] { return words(); });

    // Mixing operator() with Uniform53 consumes two consecutive words without
    // skipping a lone word in the Philox block.
    PhiloxRng mixed_rng{7, 0xBEEFCAFE, 3};
    PhiloxStream const mixed_stream{7, 0xBEEFCAFE, 3};
    static_cast<void>(mixed_rng());
    double const got_mixed = mixed_rng.draw(Uniform53{1.0, 2.0});
    double const want_mixed =
        SHiP::random::to_uniform53(mixed_stream.word(1), mixed_stream.word(2), 1.0, 2.0);
    if (got_mixed != want_mixed) {
        std::println("mixed Uniform53: got {:a}, expected {:a}", got_mixed, want_mixed);
        ++failures;
    }

    // Single-draw Gaussian (cosine branch) matches historical values.
    PhiloxRng e{99, 0x12345678, 0};
    constexpr Gaussian gdist{10.0, 0.5};
    failures += check(
        "Gaussian(10, 0.5)",
        std::array{0x1.32818172155cap+3, 0x1.39a9d1fb0dfabp+3, 0x1.4921dfa48ac1dp+3,
                   0x1.4add79e0a32a7p+3, 0x1.379f710495434p+3},
        [&] { return gdist(e); }, 1e-13);

    // Paired Gaussian matches eval_block() and at() bit-for-bit.
    PhiloxRng gp{99, 0x12345678, 0};
    PhiloxStream const gs{99, 0x12345678, 0};
    auto const p0 = gdist.pair(gp);
    auto const p1 = gdist.pair(gp);
    auto const blk = gdist.eval_block(gs.block(0));
    std::array<double, 4> const paired{p0[0], p0[1], p1[0], p1[1]};
    for (std::size_t i = 0; i < 4; ++i) {
        if (paired.at(i) != blk.at(i) || paired.at(i) != gdist.at(gs, i)) {
            std::println("Gaussian pair/block/at mismatch at {}", i);
            ++failures;
        }
    }

    failures += check_cursor_operations();
    failures += check_urbg_interop();

    if (failures == 0) {
        std::println("all PhiloxRng sequences match");
    }
    return failures == 0 ? 0 : 1;
}
