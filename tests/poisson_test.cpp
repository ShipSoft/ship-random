// SPDX-FileCopyrightText: 2026 CERN for the benefit of the SHiP Collaboration
//
// SPDX-License-Identifier: LGPL-3.0-or-later

// Checks that poisson() draws the Poisson distribution, with each of its
// algorithms (counting arrivals below a mean of 1e-4, multiplying uniforms
// below 10, PTRS from there on), from PhiloxRng and from the standard Mersenne
// twisters (32- and 64-bit words), and its log(k!) helper. stream_pin_test
// pins the sequences it draws; this test checks what they are drawn from: the
// sample mean and variance against the mean, and a chi-squared test of the
// counts against the Poisson probabilities, or, for means too large to bin
// count by count, against the normal limit. It also checks the log-probability
// PTRS accepts against, up to the largest mean, and the two ends of the range
// that sampling cannot reach: P(k ≥ 1) at means far below 2^-32, and the
// counts one by one 3σ from a mean of 1e15. The seeds are fixed, so the
// outcome is too, and every bound sits at about five standard deviations.

#include <SHiP/random/philox_rng.hpp>
#include <SHiP/random/poisson.hpp>
#include <SHiP/random/views.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <limits>
#include <map>
#include <numbers>
#include <print>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using SHiP::random::kMaxPoissonMean;
using SHiP::random::PhiloxRng;
using SHiP::random::poisson;
using SHiP::random::Precision;

constexpr int kDraws = 100000;

int failures = 0;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

// Tolerance checks below are written as !(|got - want| <= tol), so that a NaN
// fails them.

void expect(bool ok, std::string_view what) {
    if (!ok) {
        std::println("FAILED: {}", what);
        ++failures;
    }
}

// std::lgamma, as an independent reference for log(k!). glibc's writes the
// global signgam, which is why the header has its own log_factorial, but this
// test runs on one thread.
double reference_log_factorial(std::int64_t k) {
    return std::lgamma(static_cast<double>(k) + 1.0);  // NOLINT(concurrency-mt-unsafe)
}

// log of the Poisson probability of k at `mean`.
double log_pmf(std::int64_t k, double mean) {
    return (static_cast<double>(k) * std::log(mean)) - mean - reference_log_factorial(k);
}

void check_log_factorial() {
    auto const check = [](std::int64_t k) {
        double const got = SHiP::random::detail::log_factorial(k);
        double const want = reference_log_factorial(k);
        if (!(std::abs(got - want) <= 1e-12 * std::max(1.0, std::abs(want)))) {
            std::println("FAILED: log_factorial({}) = {:a}, lgamma gives {:a}", k, got, want);
            ++failures;
        }
    };
    for (std::int64_t k = 0; k <= 2000; ++k) {
        check(k);
    }
    for (std::int64_t const k :
         {10'000LL, 1'000'000LL, 1'000'000'000LL, 1'000'000'000'000LL, 1'000'000'000'000'000LL}) {
        check(k);
    }
}

using SHiP::random::detail::log_poisson_probability;

// detail::log_poisson_probability, which PTRS accepts against, against
// k log(mean) - mean - log(k!) with std::lgamma, up to means where that form
// is still accurate to its own rounding, about 1e-16 of k log(mean).
void check_log_poisson_probability_against_reference() {
    for (double const mean : {10.0, 37.5, 250.0, 1e4, 1e6}) {
        double const spread = (12.0 * std::sqrt(mean)) + 5.0;
        auto const lo = static_cast<std::int64_t>(std::max(0.0, std::floor(mean - spread)));
        auto const hi = static_cast<std::int64_t>(std::ceil(mean + spread));
        auto const step = std::max<std::int64_t>(1, static_cast<std::int64_t>(spread / 200.0));
        for (std::int64_t k = lo; k <= hi; k += step) {
            double const got = log_poisson_probability(k, mean);
            double const want = log_pmf(k, mean);
            auto const kd = static_cast<double>(k);
            double const tol = 1e-12 * ((kd * std::log(mean)) + mean + 1.0);
            if (!(std::abs(got - want) <= tol)) {
                std::println("FAILED: log_poisson_probability({}, {}) = {}, reference {}", k, mean,
                             got, want);
                ++failures;
            }
        }
    }
}

// The same up to the largest mean, where the reference form is off by units:
// successive probabilities must differ by log(mean / (k + 1)), and at k = mean
// the probability is 1 / sqrt(2π mean) times exp(-1/(12 mean)).
void check_log_poisson_probability_at_large_means() {
    for (double const mean : {1e9, 1e12, kMaxPoissonMean}) {
        for (double const z : {-10.0, -3.0, -1.0, 0.0, 1.0, 3.0, 10.0}) {
            auto const k = static_cast<std::int64_t>(std::round(mean + (z * std::sqrt(mean))));
            auto const kd = static_cast<double>(k);
            double const got =
                log_poisson_probability(k + 1, mean) - log_poisson_probability(k, mean);
            double const want = std::log1p((mean - (kd + 1.0)) / (kd + 1.0));
            if (!(std::abs(got - want) <= 1e-9)) {
                std::println("FAILED: mean {}, k {}: log p(k+1) - log p(k) = {}, expected {}", mean,
                             k, got, want);
                ++failures;
            }
        }
        auto const mode = static_cast<std::int64_t>(mean);
        double const got = log_poisson_probability(mode, mean);
        double const want =
            -(0.5 * std::log(2.0 * std::numbers::pi * mean)) - (1.0 / (12.0 * mean));
        if (!(std::abs(got - want) <= 1e-12)) {
            std::println("FAILED: log_poisson_probability({}, {}) = {}, expected {}", mode, mean,
                         got, want);
            ++failures;
        }
    }
}

void check_arguments() {
    auto const throws = [](double mean) {
        try {
            PhiloxRng rng{1};
            static_cast<void>(poisson(rng, mean));
        } catch (std::invalid_argument const&) {
            return true;
        }
        return false;
    };
    expect(throws(-1.0), "poisson(-1) throws");
    expect(throws(std::numeric_limits<double>::quiet_NaN()), "poisson(NaN) throws");
    expect(throws(std::numeric_limits<double>::infinity()), "poisson(inf) throws");
    expect(throws(2.0 * kMaxPoissonMean), "poisson above the maximum mean throws");

    PhiloxRng rng{1};
    bool all_zero = true;
    for (int i = 0; i < 100; ++i) {
        all_zero = all_zero && poisson(rng, 0.0) == 0;
    }
    expect(all_zero, "poisson(0) is always 0");
}

// A 32-bit generator that returns the given words first and then those of
// `tail`, counting how many it has returned.
class ScriptedWords {
   public:
    using result_type = std::uint32_t;
    static constexpr result_type min() { return 0; }
    static constexpr result_type max() { return std::numeric_limits<result_type>::max(); }

    ScriptedWords(std::span<result_type const> words, std::mt19937& tail)
        : words_{words}, tail_{&tail} {}

    result_type operator()() {
        result_type const word = drawn_ < words_.size() ? words_[drawn_] : (*tail_)();
        ++drawn_;
        return word;
    }
    [[nodiscard]] std::size_t drawn() const { return drawn_; }

   private:
    std::span<result_type const> words_;
    std::mt19937* tail_;
    std::size_t drawn_ = 0;
};

// detail::uniform_below compares the words, as digits after the binary point,
// with those of p, and stops at the first that differs: true if the word is
// below p's, false if above, or if every digit of p has been matched.
void check_uniform_below(std::uint32_t seed) {
    using SHiP::random::detail::uniform_below;
    struct Script {
        double p;
        std::vector<std::uint32_t> words;
        bool below;
        std::size_t drawn;
    };
    std::vector<std::uint32_t> const zeros(33, 0U);  // 2^-1074 is in the 34th word
    auto const with_zeros = [&zeros](std::uint32_t last) {
        std::vector<std::uint32_t> words = zeros;
        words.push_back(last);
        return words;
    };
    std::vector<Script> const scripts{
        {.p = 0.5, .words = {0x7FFFFFFFU}, .below = true, .drawn = 1},
        {.p = 0.5, .words = {0x80000000U}, .below = false, .drawn = 1},
        {.p = 1.0, .words = {0xFFFFFFFFU}, .below = true, .drawn = 1},
        {.p = 0.0, .words = {}, .below = false, .drawn = 0},
        // 3 2^-50 is 0x0000C000 in the second word.
        {.p = 0x3p-50, .words = {1U}, .below = false, .drawn = 1},
        {.p = 0x3p-50, .words = {0U, 0xBFFFU}, .below = true, .drawn = 2},
        {.p = 0x3p-50, .words = {0U, 0xC000U}, .below = false, .drawn = 2},
        // The smallest double: 2^14 in the 34th word.
        {.p = 0x1p-1074, .words = with_zeros(0x3FFFU), .below = true, .drawn = 34},
        {.p = 0x1p-1074, .words = with_zeros(0x4000U), .below = false, .drawn = 34},
    };
    std::mt19937 tail{seed};  // never reached: each script has the words it needs
    for (auto const& script : scripts) {
        ScriptedWords g{script.words, tail};
        bool const below = uniform_below(g, script.p);
        if (below != script.below || g.drawn() != script.drawn) {
            std::println("FAILED: uniform_below({:a}) after {} words: {} from {} words", script.p,
                         script.words.size(), below, g.drawn());
            ++failures;
        }
    }
}

// P(k ≥ 1) = 1 - exp(-mean) at means so small that sampling would never see a
// count: summed over every first word, with the second word on a grid of
// kSecond values. uniform_below returns false as soon as a word is above the
// digits of p = 1 - exp(-mean), so only first words up to p's first 32 binary
// digits (below kEnd for these means) can give a count. Those are all tried,
// and a sample of the others, up to 2^32 - 1, must give none.
void check_small_mean_probability(double mean, std::uint32_t seed) {
    constexpr std::uint32_t kEnd = 1U << 10U;
    constexpr std::uint32_t kSecond = 512;
    constexpr std::uint32_t kSecondStep = 1U << 23U;  // 2^32 / kSecond
    std::mt19937 tail{seed};
    double nonzero = 0.0;  // in units of 2^-32 / kSecond
    auto const try_first = [&](std::uint32_t first) {
        for (std::uint32_t i = 0; i < kSecond; ++i) {
            auto const offset = static_cast<std::uint32_t>(tail() % kSecondStep);
            std::array<std::uint32_t, 2> const words{first, (i * kSecondStep) + offset};
            ScriptedWords g{words, tail};
            if (poisson(g, mean) > 0) {
                nonzero += 1.0;
            }
        }
    };
    for (std::uint32_t first = 0; first < kEnd; ++first) {
        try_first(first);
    }
    double const got = nonzero * 0x1p-32 / kSecond;
    double const want = -std::expm1(-mean);
    if (!(std::abs(got - want) <= 0.01 * want)) {
        std::println("FAILED: mean {}: P(k >= 1) = {:.6g}, expected {:.6g}", mean, got, want);
        ++failures;
    }
    for (int i = 0; i < 1000; ++i) {
        auto const offset = static_cast<std::uint32_t>(
            tail() % (std::numeric_limits<std::uint32_t>::max() - kEnd + 1U));
        std::array<std::uint32_t, 1> const first{kEnd + offset};
        ScriptedWords g{first, tail};
        if (poisson(g, mean) != 0) {
            std::println("FAILED: mean {}: first word {:#x} gives a count", mean, first[0]);
            ++failures;
            break;
        }
    }
}

// A 64-bit generator whose words all lie in [w0, w0 + 64) 2^-32, with random
// lower bits: it draws the uniforms conditioned on a window 64 steps of the
// 32-bit grid wide.
class WindowWords {
   public:
    using result_type = std::uint64_t;
    static constexpr result_type min() { return 0; }
    static constexpr result_type max() { return std::numeric_limits<result_type>::max(); }

    WindowWords(std::uint32_t w0, std::uint64_t seed) : w0_{w0}, rng_{seed} {}

    result_type operator()() {
        std::uint64_t const x = rng_();
        std::uint64_t const top = w0_ + (x >> 58U);  // w0 + 0 ... 63
        return (top << 32U) | (x & 0xFFFFFFFFU);
    }

   private:
    std::uint64_t w0_;
    std::mt19937_64 rng_;
};

// The counts one by one 3σ below a mean of 1e15, whose probabilities (1e-10
// each) no sample could resolve. With every uniform in the window that PTRS
// maps there (u = U - 0.5 near -0.468, found from the header's formula), v is
// far below the acceptance probability of about 0.25, so every candidate is
// accepted, and each count in the window comes up in proportion to the length
// of u that maps to it. That length, and the Poisson probability, change by
// 1e-6 across the 29 counts the window covers, so exact draws give them equal
// shares. On a 2^-32 grid, u would take 64 values here, 2 or 3 per count. It
// draws with the default Bits32, which at this mean draws the same 53-bit
// uniforms as Bits53 (check_bits53_switch).
void check_counts_near_3_sigma() {
    constexpr std::uint32_t kWindowStart = 138900785;  // U = 0.032340, z = -3.0
    constexpr int kDraws3Sigma = 30000;
    WindowWords g{kWindowStart, 3};
    std::map<std::int64_t, int> counts;
    for (int i = 0; i < kDraws3Sigma; ++i) {
        ++counts[poisson(g, kMaxPoissonMean)];
    }
    std::string_view const what = "mean 1e15 at 3σ";
    double const lo_z =
        (static_cast<double>(counts.begin()->first) - kMaxPoissonMean) / std::sqrt(kMaxPoissonMean);
    auto const span = counts.rbegin()->first - counts.begin()->first;
    if (lo_z < -3.01 || lo_z > -2.99 || span < 25 || span > 32) {
        std::println("FAILED: {}: counts from z = {} over {} integers", what, lo_z, span + 1);
        ++failures;
        return;
    }
    // The first and last count are only partly covered by the window.
    double observed_total = 0.0;
    for (std::int64_t k = counts.begin()->first + 1; k < counts.rbegin()->first; ++k) {
        observed_total += counts[k];
    }
    auto const bins = static_cast<double>(span - 1);
    double const e = observed_total / bins;
    double chi2 = 0.0;
    for (std::int64_t k = counts.begin()->first + 1; k < counts.rbegin()->first; ++k) {
        double const o = counts[k];
        chi2 += (o - e) * (o - e) / e;
    }
    double const dof = bins - 1.0;
    if (chi2 > dof + (5.0 * std::sqrt(2.0 * dof))) {
        std::println("FAILED: {}: chi2 {:.1f} for {} degrees of freedom", what, chi2, dof);
        ++failures;
    }
}

// From a mean of 1e4 on, poisson() draws 53-bit uniforms whatever the
// precision asked for: Bits32 and Bits53 draw the same counts from two
// generators with the same seed, and leave them at the same word. Just below,
// Bits32 takes one 32-bit word per uniform and Bits53 two, so they don't. The
// switch is written out as 1e4, the documented value, rather than taken from
// detail::kBits53FromMean, so that moving it either way fails here.
void check_bits53_switch() {
    constexpr double kSwitch = 1e4;
    constexpr int kSwitchDraws = 100;
    auto const same = [](double mean) {
        PhiloxRng bits32{2026, 0x50495353, 9};
        PhiloxRng bits53{2026, 0x50495353, 9};
        bool equal = true;
        for (int i = 0; i < kSwitchDraws; ++i) {
            std::int64_t const k32 = poisson(bits32, mean, Precision::Bits32);
            std::int64_t const k53 = poisson(bits53, mean, Precision::Bits53);
            equal = equal && k32 == k53;
        }
        return equal && bits32() == bits53();
    };
    for (double const mean : {kSwitch, 4e4, 1e9, kMaxPoissonMean}) {
        expect(same(mean), std::format("mean {}: Bits32 draws the same counts as Bits53", mean));
    }
    double const below = std::nextafter(kSwitch, 0.0);
    expect(!same(below), std::format("mean {}: Bits32 draws other counts than Bits53", below));
}

// Arrivals take single 32-bit words, so a Bits53 uniform drawn after an odd
// number of them takes one word from this block and one from the next.
void check_mixed_width_draws() {
    PhiloxRng g{12345};
    for (int i = 0; i < 3; ++i) {
        expect(poisson(g, 1e-9, Precision::Bits53) == 0, "no arrival at a mean of 1e-9");
    }
    expect(g.position() == 3, "each arrival test takes one word");
    expect(poisson(g, 1.0, Precision::Bits53) == 1, "pinned count from a straddling draw");
    expect(g.position() == 7, "a straddling draw skips no word");
}

void check_poisson_object() {
    // Immutable Poisson<P> distribution object: create() factory, bit-identity
    // with poisson(), views::samples, and fill().
    using SHiP::random::DistributionError;
    using SHiP::random::PhiloxStream;
    using SHiP::random::Poisson;
    using SHiP::random::Poisson53;

    auto const bad_neg = Poisson<>::create(-0.5);
    expect(!bad_neg && bad_neg.error() == DistributionError::InvalidMean,
           "Poisson::create(-0.5) returns InvalidMean");
    auto const bad_nan = Poisson<>::create(std::numeric_limits<double>::quiet_NaN());
    expect(!bad_nan && bad_nan.error() == DistributionError::InvalidMean,
           "Poisson::create(NaN) returns InvalidMean");
    auto const bad_big = Poisson53::create(2.0 * kMaxPoissonMean);
    expect(!bad_big && bad_big.error() == DistributionError::InvalidMean,
           "Poisson53::create(>max) returns InvalidMean");

    auto const ok = Poisson<>::create(42.5);
    expect(ok.has_value() && ok->mean() == 42.5, "Poisson::create(42.5) succeeds");

    for (double const mean : {0.0, 3.7, 250.0}) {
        PhiloxRng a{99, 0x50495353, 1};
        PhiloxRng b{99, 0x50495353, 1};
        Poisson const dist{mean};
        for (int i = 0; i < 200; ++i) {
            expect(dist(a) == poisson(b, mean), "Poisson(rng) matches poisson(rng, mean)");
        }
        PhiloxRng c{99, 0x50495353, 2};
        PhiloxRng d{99, 0x50495353, 2};
        Poisson53 const dist53{mean};
        for (int i = 0; i < 200; ++i) {
            expect(dist53(c) == poisson(d, mean, Precision::Bits53),
                   "Poisson53(rng) matches poisson(rng, mean, Bits53)");
        }
    }

    PhiloxStream const s{2026, 0x50495353, 42};
    Poisson const pdist{25.0};
    constexpr std::size_t kCount = 64;
    std::vector<std::int64_t> filled(kCount);
    SHiP::random::fill(filled, s, pdist);
    auto const view = SHiP::random::views::samples(s, pdist, kCount);
    for (std::size_t i = 0; i < kCount; ++i) {
        expect(filled[i] == view[static_cast<std::ptrdiff_t>(i)],
               "fill(Poisson) matches views::samples(Poisson)");
    }
    PhiloxRng cursor{s};
    expect(pdist.from(s) == pdist(cursor), "Poisson::from(stream) matches cursor");
}

// The generators drawn from: PhiloxRng, and two standard engines that any
// standard library implements the same way, with 32-bit and 64-bit words.
enum class Engine : std::uint8_t { Philox, Mt19937, Mt19937_64 };

struct Case {
    double mean;
    Precision precision;
    Engine engine = Engine::Philox;
    bool arrivals = false;  // detail::poisson_arrivals at any mean, not poisson()
};

std::string_view engine_name(Engine engine) {
    switch (engine) {
        case Engine::Mt19937:
            return "mt19937";
        case Engine::Mt19937_64:
            return "mt19937_64";
        case Engine::Philox:
            break;
    }
    return "PhiloxRng";
}

std::string label(Case const& c) {
    std::string_view const bits = c.precision == Precision::Bits53 ? "Bits53" : "Bits32";
    return std::format("{} {}{}", engine_name(c.engine), bits, c.arrivals ? " arrivals" : "");
}

// kDraws counts drawn at one mean, and the first two moments of their
// distance from it. Taken about the mean, the moments stay accurate at means
// of 1e15, where the sum of squared counts would not.
struct Sample {
    std::map<std::int64_t, int> counts;
    double sum = 0.0;
    double sum_sq = 0.0;
    int negative = 0;
};

template <SHiP::random::FullWordGenerator G>
Sample draw_sample(G& rng, Case const& c) {
    Sample sample;
    for (int i = 0; i < kDraws; ++i) {
        std::int64_t const k =
            c.arrivals ? SHiP::random::detail::poisson_arrivals(rng, c.mean, c.precision)
                       : poisson(rng, c.mean, c.precision);
        if (k < 0) {
            ++sample.negative;
            continue;
        }
        ++sample.counts[k];
        double const d = static_cast<double>(k) - c.mean;
        sample.sum += d;
        sample.sum_sq += d * d;
    }
    return sample;
}

// A fresh generator of the case's engine, seeded apart for each case.
Sample draw_sample(Case const& c, std::uint64_t substream) {
    constexpr std::uint32_t kSeed = 20261207;
    if (c.engine == Engine::Mt19937) {
        std::mt19937 rng{kSeed + static_cast<std::uint32_t>(substream)};
        return draw_sample(rng, c);
    }
    if (c.engine == Engine::Mt19937_64) {
        std::mt19937_64 rng{kSeed + substream};
        return draw_sample(rng, c);
    }
    PhiloxRng rng{kSeed, 0x50495353, substream};
    return draw_sample(rng, c);
}

// Mean and variance, both equal to the Poisson mean.
void check_moments(Case const& c, Sample const& sample) {
    double const n = kDraws;
    double const offset = sample.sum / n;  // sample mean - mean
    double const sample_mean = c.mean + offset;
    double const sample_var = (sample.sum_sq - (n * offset * offset)) / (n - 1.0);
    double const mean_sigma = std::sqrt(c.mean / n);
    double const var_sigma = std::sqrt((c.mean + (2.0 * c.mean * c.mean)) / n);
    if (!(std::abs(sample_mean - c.mean) <= 5.0 * mean_sigma)) {
        std::println("FAILED: mean {} {}: sample mean {}", c.mean, label(c), sample_mean);
        ++failures;
    }
    if (!(std::abs(sample_var - c.mean) <= 5.0 * var_sigma)) {
        std::println("FAILED: mean {} {}: sample variance {}", c.mean, label(c), sample_var);
        ++failures;
    }
}

double expected_count(std::int64_t k, double mean) {
    return kDraws * std::exp(log_pmf(k, mean));
}

// The counts expected at least 5 times: one run around the mode.
struct Range {
    std::int64_t lo;
    std::int64_t hi;
};

Range central_range(double mean) {
    auto const mode = static_cast<std::int64_t>(std::floor(mean));
    Range range{.lo = mode, .hi = mode};
    while (range.lo > 0 && expected_count(range.lo - 1, mean) >= 5.0) {
        --range.lo;
    }
    while (expected_count(range.hi + 1, mean) >= 5.0) {
        ++range.hi;
    }
    return range;
}

// What a tail outside the central range holds and is expected to hold.
struct Tail {
    int observed = 0;
    double expected = 0.0;
};

std::pair<Tail, Tail> tails(Case const& c, Sample const& sample, Range const& range) {
    Tail below;
    Tail above;
    for (auto const& [k, observed] : sample.counts) {
        if (k < range.lo) {
            below.observed += observed;
        } else if (k > range.hi) {
            above.observed += observed;
        }
    }
    double expected_inside = 0.0;
    for (std::int64_t k = range.lo; k <= range.hi; ++k) {
        expected_inside += expected_count(k, c.mean);
    }
    // Below the range, each term is k / mean times the one above it, so the
    // terms shrink faster than geometrically going down. Those under 1e-20 add
    // up to far less than the last bit of the sum, so the sum starts at the
    // first term to reach 1e-20 and runs upwards, as it would from k = 0.
    std::int64_t first = range.lo;
    while (first > 0 && expected_count(first - 1, c.mean) >= 1e-20) {
        --first;
    }
    for (std::int64_t k = first; k < range.lo; ++k) {
        below.expected += expected_count(k, c.mean);
    }
    above.expected = kDraws - expected_inside - below.expected;
    return {below, above};
}

// Chi-squared of the counts against the Poisson probabilities, over the
// central range plus one bin for each tail expected at least 5 times. A
// thinner tail must not hold more than five standard deviations (plus 5)
// above what it expects.
void check_chi2(Case const& c, Sample const& sample) {
    Range const range = central_range(c.mean);
    double chi2 = 0.0;
    for (std::int64_t k = range.lo; k <= range.hi; ++k) {
        double const e = expected_count(k, c.mean);
        auto const it = sample.counts.find(k);
        double const o = it == sample.counts.end() ? 0.0 : it->second;
        chi2 += (o - e) * (o - e) / e;
    }
    int bins = static_cast<int>(range.hi - range.lo + 1);
    auto const [below, above] = tails(c, sample, range);
    for (Tail const& tail : {below, above}) {
        double const o = tail.observed;
        double const e = tail.expected;
        if (e >= 5.0) {
            chi2 += (o - e) * (o - e) / e;
            ++bins;
        } else if (o > e + (5.0 * std::sqrt(std::max(e, 0.0))) + 5.0) {
            std::println("FAILED: mean {} {}: {} counts in a tail expecting {:.3g}", c.mean,
                         label(c), tail.observed, e);
            ++failures;
        }
    }
    double const dof = bins - 1;
    if (chi2 > dof + (5.0 * std::sqrt(2.0 * dof))) {
        std::println("FAILED: mean {} {}: chi2 {:.1f} for {} degrees of freedom", c.mean, label(c),
                     chi2, dof);
        ++failures;
    }
}

// Above this mean, check_chi2's count-by-count bins are too many and its
// reference probabilities too inexact, so check_normal_shape takes over.
constexpr double kMaxCountByCountMean = 1e7;

// For large means: chi-squared of (k - mean) / sqrt(mean) in 16 bins against
// the normal distribution the Poisson tends to. Their difference, set by the
// skewness 1 / sqrt(mean), moves no bin by more than about two counts from
// 1e7 on and well under one from 1e9, against fluctuations of at least five.
void check_normal_shape(Case const& c, Sample const& sample) {
    constexpr int kInnerBins = 14;
    constexpr double kZLow = -3.5;
    constexpr double kZWidth = 0.5;
    std::array<int, kInnerBins + 2> observed{};  // below kZLow, inner, above
    double const sigma = std::sqrt(c.mean);
    for (auto const& [k, count] : sample.counts) {
        double const z = (static_cast<double>(k) - c.mean) / sigma;
        double const bin = std::floor((z - kZLow) / kZWidth);
        std::size_t const index =
            bin < 0.0 ? 0 : static_cast<std::size_t>(std::min(bin + 1.0, kInnerBins + 1.0));
        observed.at(index) += count;
    }
    auto const normal_cdf = [](double z) { return 0.5 * std::erfc(-z / std::numbers::sqrt2); };
    double chi2 = 0.0;
    for (std::size_t i = 0; i < observed.size(); ++i) {
        double const z_lo = kZLow + ((static_cast<double>(i) - 1.0) * kZWidth);
        double const p_lo = i == 0 ? 0.0 : normal_cdf(z_lo);
        double const p_hi = i == observed.size() - 1 ? 1.0 : normal_cdf(z_lo + kZWidth);
        double const e = kDraws * (p_hi - p_lo);
        double const o = observed.at(i);
        chi2 += (o - e) * (o - e) / e;
    }
    double const dof = static_cast<double>(observed.size()) - 1.0;
    if (chi2 > dof + (5.0 * std::sqrt(2.0 * dof))) {
        std::println(
            "FAILED: mean {} {}: chi2 {:.1f} against the normal limit for {} degrees "
            "of freedom",
            c.mean, label(c), chi2, dof);
        ++failures;
    }
}

void check_distribution(Case const& c, std::uint64_t substream) {
    Sample const sample = draw_sample(c, substream);
    if (sample.negative > 0) {
        std::println("FAILED: mean {} {}: {} negative counts", c.mean, label(c), sample.negative);
        ++failures;
        return;
    }
    check_moments(c, sample);
    if (c.mean <= kMaxCountByCountMean) {
        check_chi2(c, sample);
    } else {
        check_normal_shape(c, sample);
    }
}

}  // namespace

int main() {
    check_log_factorial();
    check_log_poisson_probability_against_reference();
    check_log_poisson_probability_at_large_means();
    check_arguments();
    check_uniform_below(1);
    std::uint32_t seed = 77;
    for (double const mean : {2e-10, 1e-9, 1e-7}) {
        check_small_mean_probability(mean, seed++);
    }
    check_counts_near_3_sigma();
    check_bits53_switch();
    check_mixed_width_draws();
    check_poisson_object();

    // Means on both sides of each switch, up to photon counts of a million,
    // and on to the largest mean; then the standard engines. From 1e4 on,
    // Bits32 draws 53-bit uniforms too. Counting arrivals is exact at any
    // mean, so it is also checked where it has counts to bin.
    constexpr std::array kCases{
        Case{.mean = 9e-5, .precision = Precision::Bits32},
        Case{.mean = 0.5, .precision = Precision::Bits32, .arrivals = true},
        Case{.mean = 3.7, .precision = Precision::Bits53, .arrivals = true},
        Case{.mean = 0.05, .precision = Precision::Bits32},
        Case{.mean = 1.0, .precision = Precision::Bits32},
        Case{.mean = 3.7, .precision = Precision::Bits32},
        Case{.mean = 3.7, .precision = Precision::Bits53},
        Case{.mean = 9.99, .precision = Precision::Bits32},
        Case{.mean = 10.0, .precision = Precision::Bits32},
        Case{.mean = 25.0, .precision = Precision::Bits32},
        Case{.mean = 100.0, .precision = Precision::Bits32},
        Case{.mean = 100.0, .precision = Precision::Bits53},
        Case{.mean = 1e4, .precision = Precision::Bits32},
        Case{.mean = 1e6, .precision = Precision::Bits32},
        Case{.mean = 1e9, .precision = Precision::Bits32},
        Case{.mean = 1e12, .precision = Precision::Bits32},
        Case{.mean = kMaxPoissonMean, .precision = Precision::Bits32},
        Case{.mean = kMaxPoissonMean, .precision = Precision::Bits53},
        // Any generator with full 32- or 64-bit words, both algorithms.
        Case{.mean = 3.7, .precision = Precision::Bits32, .engine = Engine::Mt19937},
        Case{.mean = 250.0, .precision = Precision::Bits53, .engine = Engine::Mt19937},
        Case{.mean = 3.7, .precision = Precision::Bits53, .engine = Engine::Mt19937_64},
        Case{.mean = 250.0, .precision = Precision::Bits32, .engine = Engine::Mt19937_64},
        Case{.mean = 1e6, .precision = Precision::Bits53, .engine = Engine::Mt19937_64},
    };
    std::uint64_t substream = 0;
    for (auto const& c : kCases) {
        check_distribution(c, substream++);
    }

    if (failures == 0) {
        std::println("poisson draws match the Poisson distribution in {} cases", kCases.size());
    }
    return failures == 0 ? 0 : 1;
}
