// SPDX-FileCopyrightText: 2026 CERN for the benefit of the SHiP Collaboration
//
// SPDX-License-Identifier: LGPL-3.0-or-later

// Checks that poisson() draws the Poisson distribution, on both sides of the
// switch from multiplying uniforms (mean < 10) to PTRS, from PhiloxRng and from
// the standard Mersenne twisters (32- and 64-bit words), and its log(k!)
// helper. stream_pin_test pins the sequences it draws; this test checks
// what they are drawn from: the sample mean and variance against the mean, and
// a chi-squared test of the counts against the Poisson probabilities, or, for
// means too large to bin count by count, against the normal limit. It also
// checks the log-probability PTRS accepts against, up to the largest mean. The
// seeds are fixed, so the outcome is too, and every bound sits at about five
// standard deviations.

#include <SHiP/random/philox_rng.hpp>
#include <SHiP/random/poisson.hpp>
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
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace {

using SHiP::random::kMaxPoissonMean;
using SHiP::random::PhiloxRng;
using SHiP::random::poisson;
using SHiP::random::Precision;

constexpr int kDraws = 100000;

int failures = 0;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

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
        if (std::abs(got - want) > 1e-12 * std::max(1.0, std::abs(want))) {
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
            if (std::abs(got - want) > tol) {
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
            if (std::abs(got - want) > 1e-9) {
                std::println("FAILED: mean {}, k {}: log p(k+1) - log p(k) = {}, expected {}", mean,
                             k, got, want);
                ++failures;
            }
        }
        auto const mode = static_cast<std::int64_t>(mean);
        double const got = log_poisson_probability(mode, mean);
        double const want =
            -(0.5 * std::log(2.0 * std::numbers::pi * mean)) - (1.0 / (12.0 * mean));
        if (std::abs(got - want) > 1e-12) {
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

    // The largest mean: within 1e10 (over 300 standard deviations) of it.
    auto const big = static_cast<double>(poisson(rng, kMaxPoissonMean));
    expect(std::abs(big - kMaxPoissonMean) < 1e10, "poisson(1e15) is near 1e15");
}

// The generators drawn from: PhiloxRng, and two standard engines that any
// standard library implements the same way, with 32-bit and 64-bit words.
enum class Engine : std::uint8_t { Philox, Mt19937, Mt19937_64 };

struct Case {
    double mean;
    Precision precision;
    Engine engine = Engine::Philox;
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
    return std::format("{} {}", engine_name(c.engine), bits);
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
        std::int64_t const k = poisson(rng, c.mean, c.precision);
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
    if (std::abs(sample_mean - c.mean) > 5.0 * mean_sigma) {
        std::println("FAILED: mean {} {}: sample mean {}", c.mean, label(c), sample_mean);
        ++failures;
    }
    if (std::abs(sample_var - c.mean) > 5.0 * var_sigma) {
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
    for (std::int64_t k = 0; k < range.lo; ++k) {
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

    // Means on both sides of the switch at 10, up to photon counts of a
    // million, and on to the largest mean; then the standard engines.
    constexpr std::array kCases{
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
