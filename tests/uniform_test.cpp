// SPDX-FileCopyrightText: 2026 CERN for the benefit of the SHiP Collaboration
//
// SPDX-License-Identifier: LGPL-3.0-or-later

// Checks the free uniform draws of uniform.hpp and Uniform / Uniform53: which
// generators FullWordGenerator accepts, that they reproduce PhiloxStream::uniform_at
// and PhiloxStream::uniform53_at bit-for-bit, and that they turn the words of 32-bit
// and 64-bit standard engines into exactly the doubles the header documents.

#include <SHiP/random/distributions.hpp>
#include <SHiP/random/philox_rng.hpp>
#include <SHiP/random/stream.hpp>
#include <SHiP/random/uniform.hpp>
#include <cstdint>
#include <print>
#include <random>
#include <string_view>

namespace {

using SHiP::random::FullWordGenerator;
using SHiP::random::PhiloxRng;
using SHiP::random::PhiloxStream;
using SHiP::random::Precision;
using SHiP::random::Uniform;
using SHiP::random::Uniform53;

static_assert(FullWordGenerator<PhiloxRng>);
static_assert(FullWordGenerator<std::mt19937>);
static_assert(FullWordGenerator<std::mt19937_64>);
static_assert(!FullWordGenerator<std::minstd_rand>);    // [1, 2^31 - 2]
static_assert(!FullWordGenerator<std::ranlux24_base>);  // 24-bit words

// One 64-bit word is the same as its two halves, and a 32-bit word is refused.
static_assert(SHiP::random::to_uniform53(0x123456789ABCDEF0ULL) ==
              SHiP::random::to_uniform53(0x12345678U, 0x9ABCDEF0U));
template <typename T>
concept Uniform53Word = requires(T word) { SHiP::random::to_uniform53(word); };
static_assert(Uniform53Word<std::uint64_t>);
static_assert(!Uniform53Word<std::uint32_t>);

#ifdef __cpp_lib_constexpr_cmath
static_assert(SHiP::random::to_uniform(0x80000000U, -1.0, 3.0) == 1.0);
static_assert(SHiP::random::to_uniform53(0x80000000U, 0U, -1.0, 3.0) == 1.0);
#endif

constexpr int kDraws = 10000;

int failures = 0;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

void expect_equal(std::string_view what, int i, double got, double want) {
    if (got != want) {
        std::println("FAILED: {}[{}]: got {:a}, expected {:a}", what, i, got, want);
        ++failures;
    }
}

// The same seed through free functions, PhiloxStream random-access, and Uniform objects.
void check_philox() {
    PhiloxStream const stream{7, 0xC0FFEE, 3};
    PhiloxRng free32{stream};
    PhiloxRng dist32{stream};
    PhiloxRng free53{stream};
    PhiloxRng dist53{stream};
    PhiloxRng by_precision32{stream};
    PhiloxRng by_precision53{stream};
    PhiloxRng compile_time32{stream};
    PhiloxRng compile_time53{stream};
    constexpr Uniform u32{};
    constexpr Uniform53 u53{};

    for (int i = 0; i < kDraws; ++i) {
        auto const idx = static_cast<std::uint64_t>(i);
        double const want32 = stream.uniform_at(idx);
        double const want53 = stream.uniform53_at(idx);
        expect_equal("uniform(philox)", i, SHiP::random::uniform(free32), want32);
        expect_equal("Uniform(philox)", i, u32(dist32), want32);
        expect_equal("uniform(philox, Bits32)", i,
                     SHiP::random::uniform(by_precision32, Precision::Bits32), want32);
        expect_equal("uniform<Bits32>(philox)", i,
                     SHiP::random::uniform<Precision::Bits32>(compile_time32), want32);
        expect_equal("uniform53(philox)", i, SHiP::random::uniform53(free53), want53);
        expect_equal("Uniform53(philox)", i, u53(dist53), want53);
        expect_equal("uniform(philox, Bits53)", i,
                     SHiP::random::uniform(by_precision53, Precision::Bits53), want53);
        expect_equal("uniform<Bits53>(philox)", i,
                     SHiP::random::uniform<Precision::Bits53>(compile_time53), want53);
    }
}

// A 32-bit engine: one word for uniform, the first word high for uniform53.
// std::mt19937 is specified word for word by the standard, so a second engine
// with the same seed gives the same words.
void check_32_bit_words(std::uint32_t seed) {
    std::mt19937 g{seed};
    std::mt19937 words{seed};
    for (int i = 0; i < kDraws; ++i) {
        expect_equal("uniform(mt19937)", i, SHiP::random::uniform(g),
                     static_cast<double>(words()) * 0x1p-32);
        std::uint64_t const hi = words();
        std::uint64_t const lo = words();
        expect_equal("uniform53(mt19937)", i, SHiP::random::uniform53(g),
                     static_cast<double>(((hi << 32U) | lo) >> 11U) * 0x1p-53);
    }
}

// A 64-bit engine: the top 32 bits for uniform, the top 53 for uniform53.
void check_64_bit_words(std::uint64_t seed) {
    std::mt19937_64 g{seed};
    std::mt19937_64 words{seed};
    for (int i = 0; i < kDraws; ++i) {
        expect_equal("uniform(mt19937_64)", i, SHiP::random::uniform(g),
                     static_cast<double>(words() >> 32U) * 0x1p-32);
        expect_equal("uniform53(mt19937_64)", i, SHiP::random::uniform53(g),
                     static_cast<double>(words() >> 11U) * 0x1p-53);
    }
}

}  // namespace

int main() {
    check_philox();
    check_32_bit_words(12345);
    check_64_bit_words(12345);
    if (failures == 0) {
        std::println("uniform draws match for PhiloxRng, mt19937 and mt19937_64");
    }
    return failures == 0 ? 0 : 1;
}
