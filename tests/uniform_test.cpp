// SPDX-FileCopyrightText: 2026 CERN for the benefit of the SHiP Collaboration
//
// SPDX-License-Identifier: LGPL-3.0-or-later

// Checks the free uniform draws of uniform.hpp: which generators they accept,
// that they reproduce PhiloxRng's own uniform() and uniform53(), also when the
// two are interleaved, and that they turn the words of 32-bit and 64-bit
// standard engines into exactly the doubles the header documents.

#include <SHiP/random/philox_rng.hpp>
#include <SHiP/random/uniform.hpp>
#include <cstdint>
#include <print>
#include <random>
#include <string_view>

namespace {

using SHiP::random::FullWordGenerator;
using SHiP::random::PhiloxRng;
using SHiP::random::Precision;

static_assert(FullWordGenerator<PhiloxRng>);
static_assert(FullWordGenerator<std::mt19937>);
static_assert(FullWordGenerator<std::mt19937_64>);
static_assert(!FullWordGenerator<std::minstd_rand>);    // [1, 2^31 - 2]
static_assert(!FullWordGenerator<std::ranlux24_base>);  // 24-bit words

constexpr int kDraws = 10000;

int failures = 0;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

void expect_equal(std::string_view what, int i, double got, double want) {
    if (got != want) {
        std::println("FAILED: {}[{}]: got {:a}, expected {:a}", what, i, got, want);
        ++failures;
    }
}

// The same seed through the free function and the member, bit for bit.
void check_philox() {
    PhiloxRng free32{7, 0xC0FFEE, 3};
    PhiloxRng member32{7, 0xC0FFEE, 3};
    PhiloxRng free53{7, 0xC0FFEE, 3};
    PhiloxRng member53{7, 0xC0FFEE, 3};
    PhiloxRng by_precision{7, 0xC0FFEE, 3};
    PhiloxRng reference{7, 0xC0FFEE, 3};
    for (int i = 0; i < kDraws; ++i) {
        expect_equal("uniform(philox)", i, SHiP::random::uniform(free32), member32.uniform());
        expect_equal("uniform53(philox)", i, SHiP::random::uniform53(free53),
                     member53.uniform53());
        expect_equal("uniform(philox, Bits53)", i,
                     SHiP::random::uniform(by_precision, Precision::Bits53), reference.uniform53());
    }
}

// Free and member draws interleaved, one word then two: every third draw is
// a 53-bit one with one word left in the Philox block, which the member skips.
// The free uniform53 must skip it too.
void check_philox_interleaved() {
    PhiloxRng free{11, 0xC0FFEE, 5};
    PhiloxRng member{11, 0xC0FFEE, 5};
    for (int i = 0; i < kDraws; ++i) {
        expect_equal("interleaved uniform(philox)", i, SHiP::random::uniform(free),
                     member.uniform());
        expect_equal("interleaved uniform53(philox)", i, SHiP::random::uniform53(free),
                     member.uniform53());
        expect_equal("interleaved uniform(philox, Bits53)", i,
                     SHiP::random::uniform(free, Precision::Bits53), member.uniform53());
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
    check_philox_interleaved();
    check_32_bit_words(12345);
    check_64_bit_words(12345);
    if (failures == 0) {
        std::println("uniform draws match for PhiloxRng, mt19937 and mt19937_64");
    }
    return failures == 0 ? 0 : 1;
}
