// SPDX-FileCopyrightText: 2026 CERN for the benefit of the SHiP Collaboration
//
// SPDX-License-Identifier: LGPL-3.0-or-later

// Pins every SHiP::random stream and distribution over long sequences, so any
// change to the numbers a given (seed, key_hi, substream) produces fails here.
// A deliberate stream change is a minor release under 0.x (the CMake version
// file accepts only the same minor); regenerate the tables with
// `stream_pin_test --print` and say in the changelog which streams moved.
//
// Three kinds of check:
//
// - Bit-exact uniform streams (Uniform, Uniform(lo, hi), Uniform53,
//   Uniform53(lo, hi)) are hashed over 10000 interleaved draws per stream, for
//   a grid of 84 seeds, keys and substreams including 32-bit edges and
//   substreams above 2^32 (counter word 2).
// - Bit-exact stream derivations (fork(), sample_base(), fold_in()) are hashed
//   separately over the same 84 streams so uniform and derivation regressions
//   are localised independently.
// - Distributions that go through std::log/std::cos/std::sin/std::exp
//   (Gaussian, GammaWH, BetaApprox, Poisson) can differ in the last bit between
//   maths libraries, so they are pinned to a relative tolerance: the first
//   draws and the sum of a longer run.
//
// The bit-exact hashes are identical on every IEEE-754 binary64 platform and
// with any floating-point contraction flags, because ranged multiply-adds are
// written as std::fma.

#include <SHiP/random/distributions.hpp>
#include <SHiP/random/philox_rng.hpp>
#include <SHiP/random/poisson.hpp>
#include <SHiP/random/stream.hpp>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <print>
#include <ranges>
#include <stdexcept>
#include <string_view>

namespace {

using SHiP::random::BetaApprox;
using SHiP::random::BetaApprox53;
using SHiP::random::GammaWH;
using SHiP::random::GammaWH53;
using SHiP::random::Gaussian;
using SHiP::random::Gaussian53;
using SHiP::random::PhiloxRng;
using SHiP::random::Poisson;
using SHiP::random::Poisson53;
using SHiP::random::Precision;
using SHiP::random::Stream;
using SHiP::random::Uniform;
using SHiP::random::Uniform53;

constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
constexpr std::size_t kDrawsPerStream = 10000;
constexpr int kDistributionRun = 2000;
constexpr double kDistributionTol = 1e-12;

std::uint64_t mix(std::uint64_t hash, double value) {
    auto const bits = std::bit_cast<std::uint64_t>(value);
    for (unsigned byte = 0U; byte < 8U; ++byte) {
        hash ^= (bits >> (8U * byte)) & 0xFFU;
        hash *= kFnvPrime;
    }
    return hash;
}

struct StreamPin {
    std::uint32_t seed;
    std::uint32_t key;
    std::uint64_t substream;
    std::uint64_t uniform_hash;
    std::uint64_t derived_hash;
};

// Mixes 32-bit draws (one Philox word) and 53-bit draws (two consecutive
// words) in an order that reaches every position in the four-word block for
// both. Alternate passes use ranged Uniform / Uniform53 distributions.
constexpr std::array<bool, 13> kIs53{false, true,  true,  false, false, true, false,
                                     true,  false, false, false, true,  true};

std::uint64_t hash_uniforms(std::uint32_t seed, std::uint32_t key, std::uint64_t substream) {
    PhiloxRng rng{seed, key, substream};
    constexpr Uniform u01{};
    constexpr Uniform ur{-3.0, 7.5};
    constexpr Uniform53 u53{};
    constexpr Uniform53 u53r{1e-3, 2e3};
    std::uint64_t hash = kFnvOffset;
    for (auto i = 0uz; i < kDrawsPerStream; ++i) {
        bool const ranged = ((i / kIs53.size()) % 2) == 1;
        if (kIs53.at(i % kIs53.size())) {
            hash = mix(hash, ranged ? u53r(rng) : u53(rng));
        } else {
            hash = mix(hash, ranged ? ur(rng) : u01(rng));
        }
    }
    return hash;
}

std::uint64_t hash_derivations(std::uint32_t seed, std::uint32_t key, std::uint64_t substream) {
    Stream const s{seed, key, substream};
    std::uint64_t hash = kFnvOffset;
    hash = mix(hash, s.fork().uniform_at(0));
    hash = mix(hash, s.sample_base().uniform_at(0));
    hash = mix(hash, s.fold_in(0x123456789ABCDEF0ULL).uniform53_at(0));
    return hash;
}

// clang-format off
constexpr std::array kStreams{
    // STREAM-TABLE
    StreamPin{.seed = 0x00000000U, .key = 0xBEEFCAFEU, .substream = 0x0ULL, .uniform_hash = 0x90B4A6A51E72084CULL, .derived_hash = 0x7DCEF5E666DBD0B3ULL},
    StreamPin{.seed = 0x00000000U, .key = 0xBEEFCAFEU, .substream = 0x1ULL, .uniform_hash = 0xFEBF44048183B7F7ULL, .derived_hash = 0x3ACBA8932A676C06ULL},
    StreamPin{.seed = 0x00000000U, .key = 0xBEEFCAFEU, .substream = 0x7FFFFFFFULL, .uniform_hash = 0x77A7827C1EB36A9BULL, .derived_hash = 0x51991ACFECFC502FULL},
    StreamPin{.seed = 0x00000000U, .key = 0xBEEFCAFEU, .substream = 0x80000000ULL, .uniform_hash = 0x7346178C2338502CULL, .derived_hash = 0x3CE0660D58FD8B6BULL},
    StreamPin{.seed = 0x00000000U, .key = 0xBEEFCAFEU, .substream = 0xFFFFFFFFULL, .uniform_hash = 0x2074D9F857311B69ULL, .derived_hash = 0xFD80DF4FCB15C8E7ULL},
    StreamPin{.seed = 0x00000000U, .key = 0xBEEFCAFEU, .substream = 0x100000000ULL, .uniform_hash = 0x13A5C557DF0CB3ECULL, .derived_hash = 0xCCBE83837182542CULL},
    StreamPin{.seed = 0x00000000U, .key = 0xBEEFCAFEU, .substream = 0xFFFFFFFFFFFFFFFFULL, .uniform_hash = 0xFDB701AC08BA016BULL, .derived_hash = 0x4BDC546F135E0656ULL},
    StreamPin{.seed = 0x00000000U, .key = 0x47345EEDU, .substream = 0x0ULL, .uniform_hash = 0x5F3E4ED8E6817E9CULL, .derived_hash = 0x6457C4BE78A0B988ULL},
    StreamPin{.seed = 0x00000000U, .key = 0x47345EEDU, .substream = 0x1ULL, .uniform_hash = 0x4BEBC617EA499CBEULL, .derived_hash = 0xA17F7E32E4953980ULL},
    StreamPin{.seed = 0x00000000U, .key = 0x47345EEDU, .substream = 0x7FFFFFFFULL, .uniform_hash = 0x445E0DDEFFC976FEULL, .derived_hash = 0x5D1ED37E7169CD05ULL},
    StreamPin{.seed = 0x00000000U, .key = 0x47345EEDU, .substream = 0x80000000ULL, .uniform_hash = 0x0130E54C345BE196ULL, .derived_hash = 0x707F02982C95FB79ULL},
    StreamPin{.seed = 0x00000000U, .key = 0x47345EEDU, .substream = 0xFFFFFFFFULL, .uniform_hash = 0x061D32EECE8E238FULL, .derived_hash = 0x8BEA743F7F2A256BULL},
    StreamPin{.seed = 0x00000000U, .key = 0x47345EEDU, .substream = 0x100000000ULL, .uniform_hash = 0xB9FFCB081E9ED347ULL, .derived_hash = 0x2B88A0B8550A6596ULL},
    StreamPin{.seed = 0x00000000U, .key = 0x47345EEDU, .substream = 0xFFFFFFFFFFFFFFFFULL, .uniform_hash = 0xEFA82550DAC36F8BULL, .derived_hash = 0xECFE0E3EEA338B0BULL},
    StreamPin{.seed = 0x00000000U, .key = 0x50594E49U, .substream = 0x0ULL, .uniform_hash = 0x462794D7DE2DA743ULL, .derived_hash = 0x5FA8D42C5179A407ULL},
    StreamPin{.seed = 0x00000000U, .key = 0x50594E49U, .substream = 0x1ULL, .uniform_hash = 0x6D7887FE2702AD3DULL, .derived_hash = 0xE942A1F2A67CC440ULL},
    StreamPin{.seed = 0x00000000U, .key = 0x50594E49U, .substream = 0x7FFFFFFFULL, .uniform_hash = 0xF24544D4D7C9380FULL, .derived_hash = 0x26C5B18A913A102FULL},
    StreamPin{.seed = 0x00000000U, .key = 0x50594E49U, .substream = 0x80000000ULL, .uniform_hash = 0x938BAC5EBCD1648AULL, .derived_hash = 0xD07616AB420BB75FULL},
    StreamPin{.seed = 0x00000000U, .key = 0x50594E49U, .substream = 0xFFFFFFFFULL, .uniform_hash = 0xFD7EA8ED7A11D851ULL, .derived_hash = 0xB43ABD48726F4D23ULL},
    StreamPin{.seed = 0x00000000U, .key = 0x50594E49U, .substream = 0x100000000ULL, .uniform_hash = 0x436A27475193CD95ULL, .derived_hash = 0x5404215F4677B291ULL},
    StreamPin{.seed = 0x00000000U, .key = 0x50594E49U, .substream = 0xFFFFFFFFFFFFFFFFULL, .uniform_hash = 0x608E662498F12EA8ULL, .derived_hash = 0xD356E6B89D23292CULL},
    StreamPin{.seed = 0x00000000U, .key = 0x00000000U, .substream = 0x0ULL, .uniform_hash = 0x1209FECBBB18A320ULL, .derived_hash = 0x6B12AF56EDBD1434ULL},
    StreamPin{.seed = 0x00000000U, .key = 0x00000000U, .substream = 0x1ULL, .uniform_hash = 0x751A08A01B9AEDB6ULL, .derived_hash = 0x78C5FC5E000D938CULL},
    StreamPin{.seed = 0x00000000U, .key = 0x00000000U, .substream = 0x7FFFFFFFULL, .uniform_hash = 0x8710854E223BFAF4ULL, .derived_hash = 0xBCD9883CAD4A0071ULL},
    StreamPin{.seed = 0x00000000U, .key = 0x00000000U, .substream = 0x80000000ULL, .uniform_hash = 0x0237BE729D968985ULL, .derived_hash = 0x1608F982100851FEULL},
    StreamPin{.seed = 0x00000000U, .key = 0x00000000U, .substream = 0xFFFFFFFFULL, .uniform_hash = 0x248B84280DBD9793ULL, .derived_hash = 0x718DD26CCA1FF23DULL},
    StreamPin{.seed = 0x00000000U, .key = 0x00000000U, .substream = 0x100000000ULL, .uniform_hash = 0x55672F8B4151BEC5ULL, .derived_hash = 0xAD2D6BF29A170E25ULL},
    StreamPin{.seed = 0x00000000U, .key = 0x00000000U, .substream = 0xFFFFFFFFFFFFFFFFULL, .uniform_hash = 0x300F2578DB07BCD3ULL, .derived_hash = 0x9732449A8BB44020ULL},
    StreamPin{.seed = 0x00000001U, .key = 0xBEEFCAFEU, .substream = 0x0ULL, .uniform_hash = 0x449BB171DB3CD1F4ULL, .derived_hash = 0xB0A9EF8370946D49ULL},
    StreamPin{.seed = 0x00000001U, .key = 0xBEEFCAFEU, .substream = 0x1ULL, .uniform_hash = 0xF5C66A9DBAF1B550ULL, .derived_hash = 0x05969A35B7CECBC2ULL},
    StreamPin{.seed = 0x00000001U, .key = 0xBEEFCAFEU, .substream = 0x7FFFFFFFULL, .uniform_hash = 0x7EBB789B0FEC8A8BULL, .derived_hash = 0xF10374BE8AABBB25ULL},
    StreamPin{.seed = 0x00000001U, .key = 0xBEEFCAFEU, .substream = 0x80000000ULL, .uniform_hash = 0xEA8058E7D039A426ULL, .derived_hash = 0x1E546F06F472BCF3ULL},
    StreamPin{.seed = 0x00000001U, .key = 0xBEEFCAFEU, .substream = 0xFFFFFFFFULL, .uniform_hash = 0x95EC66DD3DD0D50CULL, .derived_hash = 0xB9B4FD814172ED3EULL},
    StreamPin{.seed = 0x00000001U, .key = 0xBEEFCAFEU, .substream = 0x100000000ULL, .uniform_hash = 0xB5810EA8278BBB10ULL, .derived_hash = 0x9B8322358A002C2BULL},
    StreamPin{.seed = 0x00000001U, .key = 0xBEEFCAFEU, .substream = 0xFFFFFFFFFFFFFFFFULL, .uniform_hash = 0xCA8919ABA8333675ULL, .derived_hash = 0xE6274BEB0C23D923ULL},
    StreamPin{.seed = 0x00000001U, .key = 0x47345EEDU, .substream = 0x0ULL, .uniform_hash = 0x91723E57237269E3ULL, .derived_hash = 0x20A62C0845987591ULL},
    StreamPin{.seed = 0x00000001U, .key = 0x47345EEDU, .substream = 0x1ULL, .uniform_hash = 0x4A5E799F7CF46028ULL, .derived_hash = 0xC2E04B1D747F602AULL},
    StreamPin{.seed = 0x00000001U, .key = 0x47345EEDU, .substream = 0x7FFFFFFFULL, .uniform_hash = 0x56E010AC4D522CF8ULL, .derived_hash = 0x199FCB67A14C65E2ULL},
    StreamPin{.seed = 0x00000001U, .key = 0x47345EEDU, .substream = 0x80000000ULL, .uniform_hash = 0x602B8E842E2E7D5DULL, .derived_hash = 0x7340D007C00B49D2ULL},
    StreamPin{.seed = 0x00000001U, .key = 0x47345EEDU, .substream = 0xFFFFFFFFULL, .uniform_hash = 0xDE8FBABBAC7FC61CULL, .derived_hash = 0x02BB6ABDD2A50F04ULL},
    StreamPin{.seed = 0x00000001U, .key = 0x47345EEDU, .substream = 0x100000000ULL, .uniform_hash = 0x4C7B739282D18FC1ULL, .derived_hash = 0xAD2E7315B3967E61ULL},
    StreamPin{.seed = 0x00000001U, .key = 0x47345EEDU, .substream = 0xFFFFFFFFFFFFFFFFULL, .uniform_hash = 0x06FB448CA23F182BULL, .derived_hash = 0x9DDEC76019E5DC8EULL},
    StreamPin{.seed = 0x00000001U, .key = 0x50594E49U, .substream = 0x0ULL, .uniform_hash = 0x3F256D1C7B2FD9DCULL, .derived_hash = 0xB1C7882C5FDA8638ULL},
    StreamPin{.seed = 0x00000001U, .key = 0x50594E49U, .substream = 0x1ULL, .uniform_hash = 0xF6BDC78B6207B147ULL, .derived_hash = 0x3D5A9F2EB6126B12ULL},
    StreamPin{.seed = 0x00000001U, .key = 0x50594E49U, .substream = 0x7FFFFFFFULL, .uniform_hash = 0xC15C571469F747B5ULL, .derived_hash = 0x91DD6808EEE66FBDULL},
    StreamPin{.seed = 0x00000001U, .key = 0x50594E49U, .substream = 0x80000000ULL, .uniform_hash = 0xF603356B4BB2F594ULL, .derived_hash = 0x774A9291839AF5CFULL},
    StreamPin{.seed = 0x00000001U, .key = 0x50594E49U, .substream = 0xFFFFFFFFULL, .uniform_hash = 0xA5BBA3A8BF481B72ULL, .derived_hash = 0x84A8BDD7556C28E5ULL},
    StreamPin{.seed = 0x00000001U, .key = 0x50594E49U, .substream = 0x100000000ULL, .uniform_hash = 0xA9363FD9803D1E40ULL, .derived_hash = 0xCD8E165CF71E356BULL},
    StreamPin{.seed = 0x00000001U, .key = 0x50594E49U, .substream = 0xFFFFFFFFFFFFFFFFULL, .uniform_hash = 0x4930D6884488A58FULL, .derived_hash = 0xB581362C20670088ULL},
    StreamPin{.seed = 0x00000001U, .key = 0x00000000U, .substream = 0x0ULL, .uniform_hash = 0x7B8711E5D841D6F6ULL, .derived_hash = 0x9EA45BBC6EDB5BF2ULL},
    StreamPin{.seed = 0x00000001U, .key = 0x00000000U, .substream = 0x1ULL, .uniform_hash = 0x7F7F1FFDAE4984CEULL, .derived_hash = 0xAE1B5693CEAB72BDULL},
    StreamPin{.seed = 0x00000001U, .key = 0x00000000U, .substream = 0x7FFFFFFFULL, .uniform_hash = 0x33185D15F84864B0ULL, .derived_hash = 0x53F44590AACABDE0ULL},
    StreamPin{.seed = 0x00000001U, .key = 0x00000000U, .substream = 0x80000000ULL, .uniform_hash = 0x529FD027550E4803ULL, .derived_hash = 0xA2CF30660F105D49ULL},
    StreamPin{.seed = 0x00000001U, .key = 0x00000000U, .substream = 0xFFFFFFFFULL, .uniform_hash = 0x72C23A89749538D2ULL, .derived_hash = 0x41465CEAD64C3A03ULL},
    StreamPin{.seed = 0x00000001U, .key = 0x00000000U, .substream = 0x100000000ULL, .uniform_hash = 0x51EBEAA5FCF4B02CULL, .derived_hash = 0xE9769714BDBBA8A5ULL},
    StreamPin{.seed = 0x00000001U, .key = 0x00000000U, .substream = 0xFFFFFFFFFFFFFFFFULL, .uniform_hash = 0x5A5E705D73CB780FULL, .derived_hash = 0xCAD232315154A383ULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0xBEEFCAFEU, .substream = 0x0ULL, .uniform_hash = 0x2C2A1B6CF31EB1FAULL, .derived_hash = 0x6D3A27C4E49A1C99ULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0xBEEFCAFEU, .substream = 0x1ULL, .uniform_hash = 0x5E0145FB26A37D8CULL, .derived_hash = 0xD82CD3EDB8FF8B88ULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0xBEEFCAFEU, .substream = 0x7FFFFFFFULL, .uniform_hash = 0xF0A7ECB75A8D0C4BULL, .derived_hash = 0x1ED5C734C596C684ULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0xBEEFCAFEU, .substream = 0x80000000ULL, .uniform_hash = 0x50E6D6DDCC29430FULL, .derived_hash = 0x357D0DE79312FC5CULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0xBEEFCAFEU, .substream = 0xFFFFFFFFULL, .uniform_hash = 0x27836F769BE55EEBULL, .derived_hash = 0x5D160B52B0D9CC94ULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0xBEEFCAFEU, .substream = 0x100000000ULL, .uniform_hash = 0x675BA334F2BCD3AEULL, .derived_hash = 0xAFCAA46A1F9C35D9ULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0xBEEFCAFEU, .substream = 0xFFFFFFFFFFFFFFFFULL, .uniform_hash = 0x1E302EAFAC59188AULL, .derived_hash = 0x99CB6379BECB6EB5ULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0x47345EEDU, .substream = 0x0ULL, .uniform_hash = 0xC8AF0E5F0794DCB0ULL, .derived_hash = 0x6EEA340591B4FAE7ULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0x47345EEDU, .substream = 0x1ULL, .uniform_hash = 0xA47198C434FA0A91ULL, .derived_hash = 0x35CDDF9E20D572D4ULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0x47345EEDU, .substream = 0x7FFFFFFFULL, .uniform_hash = 0xDB65BCAA266CDBF1ULL, .derived_hash = 0xA8CF2891C3D2AD26ULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0x47345EEDU, .substream = 0x80000000ULL, .uniform_hash = 0x61353EBDCBB63793ULL, .derived_hash = 0xB323E30027D87057ULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0x47345EEDU, .substream = 0xFFFFFFFFULL, .uniform_hash = 0x288285F94608420CULL, .derived_hash = 0x2174C6766D7D7512ULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0x47345EEDU, .substream = 0x100000000ULL, .uniform_hash = 0x36EB9881CAC9528DULL, .derived_hash = 0xA7734FADA40F6458ULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0x47345EEDU, .substream = 0xFFFFFFFFFFFFFFFFULL, .uniform_hash = 0xD576108154928540ULL, .derived_hash = 0x54348E39EBDB832EULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0x50594E49U, .substream = 0x0ULL, .uniform_hash = 0x3F4A3EBE3B97F416ULL, .derived_hash = 0x33A7D531916181A1ULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0x50594E49U, .substream = 0x1ULL, .uniform_hash = 0x352FDBBFA1ED65D6ULL, .derived_hash = 0xE47F90E2F9857836ULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0x50594E49U, .substream = 0x7FFFFFFFULL, .uniform_hash = 0x61C2C4501F84F1F4ULL, .derived_hash = 0x51AF34967928965BULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0x50594E49U, .substream = 0x80000000ULL, .uniform_hash = 0xACBCA89401D5B562ULL, .derived_hash = 0x2CF7E10149FA8F84ULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0x50594E49U, .substream = 0xFFFFFFFFULL, .uniform_hash = 0x2462B04AA76BA67EULL, .derived_hash = 0xF5B8453C8E369E52ULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0x50594E49U, .substream = 0x100000000ULL, .uniform_hash = 0xA148F2DBF40ACBDBULL, .derived_hash = 0xC591B0A4FB37F306ULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0x50594E49U, .substream = 0xFFFFFFFFFFFFFFFFULL, .uniform_hash = 0xBB975FB3134FF774ULL, .derived_hash = 0xA2354153289C8326ULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0x00000000U, .substream = 0x0ULL, .uniform_hash = 0xBD9BFEA732191014ULL, .derived_hash = 0x2AC6679E205B9BE0ULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0x00000000U, .substream = 0x1ULL, .uniform_hash = 0x62A62EFE82F77F72ULL, .derived_hash = 0x230EF72FEEFD1AAEULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0x00000000U, .substream = 0x7FFFFFFFULL, .uniform_hash = 0xC71A1E4B5BCB2262ULL, .derived_hash = 0xF74869CCE56FD78CULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0x00000000U, .substream = 0x80000000ULL, .uniform_hash = 0x41D6C134DADA28DFULL, .derived_hash = 0xB0AA891B22ADA707ULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0x00000000U, .substream = 0xFFFFFFFFULL, .uniform_hash = 0x6A79587CE072C846ULL, .derived_hash = 0x3231256A2A9991C4ULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0x00000000U, .substream = 0x100000000ULL, .uniform_hash = 0xB1DEC367E3DF2C7CULL, .derived_hash = 0x49B8F91E65ECB8C4ULL},
    StreamPin{.seed = 0xFFFFFFFFU, .key = 0x00000000U, .substream = 0xFFFFFFFFFFFFFFFFULL, .uniform_hash = 0xD02AB8809B06C286ULL, .derived_hash = 0x624CAD4044223193ULL},
};
// clang-format on

struct Distribution {
    std::string_view name;
    std::array<double, 4> first;
    double run_sum;
};

Distribution measure(std::string_view name, std::invocable auto draw) {
    Distribution result{.name = name, .first = {}, .run_sum = 0.0};
    for (double& value : result.first) {
        value = draw();
    }
    for (int i = 0; i < kDistributionRun; ++i) {
        result.run_sum += draw();
    }
    return result;
}

// One fresh generator/stream per distribution, so a change in one does not
// shift the others.
std::array<Distribution, 12> measure_all() {
    PhiloxRng g32{99, 0x12345678, 7};
    PhiloxRng g53{99, 0x12345678, 7};
    Stream const gp32_stream{99, 0x12345678, 7};
    Stream const gp53_stream{99, 0x12345678, 7};
    PhiloxRng ga{2026, 0x6A6D6D61, 1};
    PhiloxRng gb{2026, 0x6A6D6D61, 2};
    PhiloxRng gc{2026, 0x6A6D6D61, 0x100000003ULL};
    PhiloxRng ba{31, 0xBE7AD157, 5};
    PhiloxRng bb{31, 0xBE7AD157, 6};
    PhiloxRng pa{17, 0x50495353, 1};
    PhiloxRng pb{17, 0x50495353, 2};
    PhiloxRng pc{17, 0x50495353, 0x100000003ULL};

    constexpr Gaussian gdist{10.0, 0.5};
    constexpr Gaussian53 gdist53{10.0, 0.5};
    GammaWH const gam1{1.0};
    GammaWH const gam2{2.5, 3.0};
    GammaWH53 const gam53{10.0, 1.0};
    BetaApprox const bet1{2.0, 5.0};
    BetaApprox53 const bet53{8.0, 3.0};
    Poisson const pois1{3.7};
    Poisson const pois2{250.0};
    Poisson53 const pois53{4e4};

    auto const count = [](std::int64_t k) { return static_cast<double>(k); };
    std::uint64_t gp32_idx = 0;
    std::uint64_t gp53_idx = 0;
    return {
        measure("Gaussian Bits32", [&] { return gdist(g32); }),
        measure("Gaussian Bits53", [&] { return gdist53(g53); }),
        measure("Gaussian paired Bits32", [&] { return gdist.at(gp32_stream, gp32_idx++); }),
        measure("Gaussian paired Bits53", [&] { return gdist53.at(gp53_stream, gp53_idx++); }),
        measure("GammaWH alpha=1", [&] { return gam1(ga); }),
        measure("GammaWH alpha=2.5 scale=3", [&] { return gam2(gb); }),
        measure("GammaWH alpha=10 Bits53", [&] { return gam53(gc); }),
        measure("BetaApprox 2,5", [&] { return bet1(ba); }),
        measure("BetaApprox 8,3 Bits53", [&] { return bet53(bb); }),
        // Both algorithms: multiplying uniforms below a mean of 10, PTRS above.
        measure("Poisson 3.7", [&] { return count(pois1(pa)); }),
        measure("Poisson 250", [&] { return count(pois2(pb)); }),
        measure("Poisson 4e4 Bits53", [&] { return count(pois53(pc)); }),
    };
}

// clang-format off
constexpr std::array<Distribution, 12> kDistributions{{
    // DISTRIBUTION-TABLE
    Distribution{.name = "Gaussian Bits32", .first = {0x1.498c18a9503c6p+3, 0x1.2a8bae9365247p+3, 0x1.3ed5a690e7547p+3, 0x1.46bd508876126p+3}, .run_sum = 0x1.38b0beb530788p+14},
    Distribution{.name = "Gaussian Bits53", .first = {0x1.302906131c82fp+3, 0x1.4b0ae8f50b2efp+3, 0x1.481f045da1d13p+3, 0x1.6366dfb94cd6bp+3}, .run_sum = 0x1.37fe2656a6531p+14},
    Distribution{.name = "Gaussian paired Bits32", .first = {0x1.498c18a9503c6p+3, 0x1.2ee7a06153af3p+3, 0x1.2a8bae9365247p+3, 0x1.3d0576c3a6265p+3}, .run_sum = 0x1.38cb74309e10ap+14},
    Distribution{.name = "Gaussian paired Bits53", .first = {0x1.302906131c82fp+3, 0x1.347d3c5ac55fdp+3, 0x1.4b0ae8f50b2efp+3, 0x1.4726dca644804p+3}, .run_sum = 0x1.384da9b6c7507p+14},
    Distribution{.name = "GammaWH alpha=1", .first = {0x1.913ab8a3ecdd8p-2, 0x1.262015272a557p+1, 0x1.4e4874da692cdp-3, 0x1.08948a55613ap+1}, .run_sum = 0x1.0024bdf715761p+11},
    Distribution{.name = "GammaWH alpha=2.5 scale=3", .first = {0x1.d8b495716e3a3p+0, 0x1.6daafa5b301dep-1, 0x1.26c03b152dfe1p+3, 0x1.f08ba56c77acdp+3}, .run_sum = 0x1.d0c0eac79bb47p+13},
    Distribution{.name = "GammaWH alpha=10 Bits53", .first = {0x1.1e1079016e85dp+3, 0x1.542a3430a6a8fp+3, 0x1.fcd805615daf5p+3, 0x1.07b403d3180e5p+2}, .run_sum = 0x1.37a560424a97fp+14},
    Distribution{.name = "BetaApprox 2,5", .first = {0x1.6a5faa9d8a72ap-3, 0x1.a72dec639e54p-2, 0x1.3632c71d4df89p-1, 0x1.f470f43efc4a7p-3}, .run_sum = 0x1.202966d443017p+9},
    Distribution{.name = "BetaApprox 8,3 Bits53", .first = {0x1.bccd27d2d03f4p-1, 0x1.69b9ea7873a6dp-1, 0x1.9f39d5f6042c4p-1, 0x1.74aad78410fa9p-1}, .run_sum = 0x1.695ffec64bf35p+10},
    Distribution{.name = "Poisson 3.7", .first = {0x1.cp+2, 0x1p+2, 0x1p+0, 0x1p+1}, .run_sum = 0x1.d19p+12},
    Distribution{.name = "Poisson 250", .first = {0x1.e2p+7, 0x1.ecp+7, 0x1.0bp+8, 0x1.fep+7}, .run_sum = 0x1.e94ap+18},
    Distribution{.name = "Poisson 4e4 Bits53", .first = {0x1.36bap+15, 0x1.364ap+15, 0x1.3692p+15, 0x1.38a4p+15}, .run_sum = 0x1.312cea8p+26},
}};
// clang-format on

bool close(double got, double want) {
    return std::abs(got - want) <= kDistributionTol * std::abs(want);
}

void print_tables() {
    std::println("    // STREAM-TABLE");
    for (auto const& stream : kStreams) {
        std::println(
            "    StreamPin{{.seed = 0x{:08X}U, .key = 0x{:08X}U, .substream = 0x{:X}ULL, "
            ".uniform_hash = 0x{:016X}ULL, .derived_hash = 0x{:016X}ULL}},",
            stream.seed, stream.key, stream.substream,
            hash_uniforms(stream.seed, stream.key, stream.substream),
            hash_derivations(stream.seed, stream.key, stream.substream));
    }
    std::println("    // DISTRIBUTION-TABLE");
    for (auto const& dist : measure_all()) {
        std::println(
            "    Distribution{{.name = \"{}\", .first = {{0x{:a}, 0x{:a}, 0x{:a}, 0x{:a}}}, "
            ".run_sum = 0x{:a}}},",
            dist.name, dist.first[0], dist.first[1], dist.first[2], dist.first[3], dist.run_sum);
    }
}

}  // namespace

// argv keeps the type the standard gives main.
int main(int argc, char** argv) {  // NOLINT(misc-const-correctness)
    if (argc > 1 && std::string_view{argv[1]} == "--print") {
        print_tables();
        return 0;
    }

    int failures = 0;
    for (auto const& stream : kStreams) {
        auto const got_u = hash_uniforms(stream.seed, stream.key, stream.substream);
        if (got_u != stream.uniform_hash) {
            std::println(
                "uniform stream seed=0x{:08X} key=0x{:08X} substream=0x{:X}: hash 0x{:016X}, "
                "expected 0x{:016X}",
                stream.seed, stream.key, stream.substream, got_u, stream.uniform_hash);
            ++failures;
        }
        auto const got_d = hash_derivations(stream.seed, stream.key, stream.substream);
        if (got_d != stream.derived_hash) {
            std::println(
                "derived stream seed=0x{:08X} key=0x{:08X} substream=0x{:X}: hash 0x{:016X}, "
                "expected 0x{:016X}",
                stream.seed, stream.key, stream.substream, got_d, stream.derived_hash);
            ++failures;
        }
    }

    auto const measured = measure_all();
    for (auto const& [got, want] : std::views::zip(measured, kDistributions)) {
        for (auto const [i, got_first, want_first] :
             std::views::zip(std::views::iota(0uz), got.first, want.first)) {
            if (!close(got_first, want_first)) {
                std::println("{}[{}]: got {:a}, expected {:a}", want.name, i, got_first,
                             want_first);
                ++failures;
            }
        }
        if (!close(got.run_sum, want.run_sum)) {
            std::println("{} sum of {} draws: got {:a}, expected {:a}", want.name, kDistributionRun,
                         got.run_sum, want.run_sum);
            ++failures;
        }
    }

    // GammaWH's documented domain: the Wilson-Hilferty approximation is not
    // used below alpha = 1.
    bool threw = false;
    try {
        static_cast<void>(GammaWH{0.5});
    } catch (std::invalid_argument const&) {
        threw = true;
    }
    if (!threw) {
        std::println("GammaWH(0.5) did not throw std::invalid_argument");
        ++failures;
    }

    if (failures == 0) {
        std::println("all {} streams and {} distributions match", kStreams.size(),
                     kDistributions.size());
    }
    return failures == 0 ? 0 : 1;
}
