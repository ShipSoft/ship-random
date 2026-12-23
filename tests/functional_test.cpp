// SPDX-FileCopyrightText: 2026 CERN for the benefit of the SHiP Collaboration
//
// SPDX-License-Identifier: LGPL-3.0-or-later

// Tests the 0.5.0 functional layer: immutable PhiloxStream & domain-separated
// splitting, C++23 range/view concepts and iterator algebra, block-at-a-time
// fill(), std::expected distribution factories, multi-threaded determinism
// sharing const PhiloxStream/distributions across threads, and statistical moments.

#include <thread>
#include <type_traits>

#include <SHiP/random/random.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <print>
#include <ranges>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using SHiP::random::BetaApprox;
using SHiP::random::BetaApprox53;
using SHiP::random::Block;
using SHiP::random::BlockDistribution;
using SHiP::random::DistributionError;
using SHiP::random::GammaWH;
using SHiP::random::GammaWH53;
using SHiP::random::Gaussian;
using SHiP::random::Gaussian53;
using SHiP::random::PhiloxRng;
using SHiP::random::PhiloxStream;
using SHiP::random::Poisson;
using SHiP::random::Poisson53;
using SHiP::random::StreamDistribution;
using SHiP::random::Uniform;
using SHiP::random::Uniform53;
namespace rviews = SHiP::random::views;

// Distribution concept checks.
static_assert(BlockDistribution<Uniform<>>);
static_assert(BlockDistribution<Uniform53>);
static_assert(BlockDistribution<Gaussian<>>);
static_assert(BlockDistribution<Gaussian53>);
static_assert(!BlockDistribution<GammaWH<>>);
static_assert(!BlockDistribution<BetaApprox<>>);
static_assert(!BlockDistribution<Poisson<>>);
static_assert(StreamDistribution<Uniform<>>);
static_assert(StreamDistribution<Gaussian<>>);
static_assert(StreamDistribution<GammaWH<>>);
static_assert(StreamDistribution<BetaApprox<>>);
static_assert(StreamDistribution<Poisson<>>);

template <typename R>
concept BoundedFunctionalView =
    std::ranges::random_access_range<R> && std::ranges::sized_range<R> &&
    std::ranges::common_range<R> && std::ranges::view<R>;

template <typename R>
concept UnboundedFunctionalView =
    std::ranges::random_access_range<R> && !std::ranges::sized_range<R> && std::ranges::view<R>;

// Compile-time verification of all bounded & unbounded view types.
static_assert(BoundedFunctionalView<decltype(rviews::blocks(PhiloxStream{1}, 10))>);
static_assert(UnboundedFunctionalView<decltype(rviews::blocks(PhiloxStream{1}))>);
static_assert(BoundedFunctionalView<decltype(rviews::split(PhiloxStream{1}, 10))>);
static_assert(UnboundedFunctionalView<decltype(rviews::split(PhiloxStream{1}))>);
static_assert(BoundedFunctionalView<decltype(rviews::words(PhiloxStream{1}, 10))>);
static_assert(UnboundedFunctionalView<decltype(rviews::words(PhiloxStream{1}))>);
static_assert(BoundedFunctionalView<decltype(rviews::uniforms(PhiloxStream{1}, 10))>);
static_assert(UnboundedFunctionalView<decltype(rviews::uniforms(PhiloxStream{1}))>);
static_assert(BoundedFunctionalView<decltype(rviews::uniforms53(PhiloxStream{1}, 10))>);
static_assert(UnboundedFunctionalView<decltype(rviews::uniforms53(PhiloxStream{1}))>);
static_assert(BoundedFunctionalView<decltype(rviews::samples(PhiloxStream{1}, Gaussian{}, 10))>);
static_assert(UnboundedFunctionalView<decltype(rviews::samples(PhiloxStream{1}, Gaussian{}))>);
static_assert(BoundedFunctionalView<decltype(rviews::samples(PhiloxStream{1}, Gaussian53{}, 10))>);
static_assert(BoundedFunctionalView<decltype(rviews::samples(PhiloxStream{1}, GammaWH{2.0}, 10))>);
static_assert(UnboundedFunctionalView<decltype(rviews::samples(PhiloxStream{1}, GammaWH{2.0}))>);
static_assert(
    BoundedFunctionalView<decltype(rviews::samples(PhiloxStream{1}, BetaApprox{2.0, 3.0}, 10))>);
static_assert(BoundedFunctionalView<decltype(rviews::samples(PhiloxStream{1}, Poisson{5.0}, 10))>);
static_assert(UnboundedFunctionalView<decltype(rviews::samples(PhiloxStream{1}, Poisson{5.0}))>);

// The block-cached views are borrowed, so their iterators may outlive them.
static_assert(std::ranges::borrowed_range<decltype(rviews::words(PhiloxStream{1}, 10))>);
static_assert(std::ranges::borrowed_range<decltype(rviews::uniforms(PhiloxStream{1}))>);
static_assert(std::ranges::borrowed_range<decltype(rviews::uniforms53(PhiloxStream{1}, 10))>);
static_assert(
    std::ranges::borrowed_range<decltype(rviews::samples(PhiloxStream{1}, Gaussian{}, 10))>);

// A block distribution that cannot be default constructed or assigned, and
// counts the blocks it evaluates.
struct CountingUniform {
    using result_type = double;
    static constexpr std::size_t block_size = 4U;

    explicit CountingUniform(int* count) : evaluated{count} {}

    [[nodiscard]] std::array<double, 4> eval_block(Block b) const noexcept {
        ++*evaluated;
        return SHiP::random::to_uniforms(b);
    }
    [[nodiscard]] static double at(PhiloxStream s, std::uint64_t index) noexcept {
        return s.uniform_at(index);
    }

    int* const evaluated;  // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
};
static_assert(BlockDistribution<CountingUniform>);
static_assert(!std::default_initializable<CountingUniform>);
static_assert(!std::is_copy_assignable_v<CountingUniform>);
static_assert(BoundedFunctionalView<decltype(rviews::samples(PhiloxStream{1},
                                                             CountingUniform{nullptr}, 10))>);
static_assert(
    UnboundedFunctionalView<decltype(rviews::samples(PhiloxStream{1}, CountingUniform{nullptr}))>);

// The types down to ThrowingMoveDist declare potentially throwing special
// members on purpose, and only exist for the concept and noexcept checks.
// NOLINTBEGIN(cppcoreguidelines-special-member-functions,modernize-use-equals-default,cert-oop54-cpp,bugprone-unsafe-to-allow-exceptions)

// Views copy block results inside noexcept functions, so a result type whose
// copies can throw must not satisfy the concept.
struct ThrowingCopy {
    ThrowingCopy() = default;
    ThrowingCopy(ThrowingCopy const& /*other*/) noexcept(false) {}
    ThrowingCopy& operator=(ThrowingCopy const& /*other*/) noexcept(false) { return *this; }
};
struct ThrowingCopyBlock {
    using result_type = ThrowingCopy;
    static constexpr std::size_t block_size = 4U;
    [[nodiscard]] std::array<ThrowingCopy, 4> eval_block(Block b) const noexcept;
    [[nodiscard]] static ThrowingCopy at(PhiloxStream s, std::uint64_t index) noexcept;
};
static_assert(!BlockDistribution<ThrowingCopyBlock>);

// Iterators also default-construct their block cache and move it, so a result
// type whose default constructor or moves can throw must not satisfy it either.
template <typename R>
struct BlockOf {
    using result_type = R;
    static constexpr std::size_t block_size = 4U;
    [[nodiscard]] std::array<R, 4> eval_block(Block b) const noexcept;
    [[nodiscard]] static R at(PhiloxStream s, std::uint64_t index) noexcept;
};
struct ThrowingDefault {
    ThrowingDefault() noexcept(false) {}
};
struct ThrowingMove {
    ThrowingMove() = default;
    ThrowingMove(ThrowingMove const& /*other*/) noexcept = default;
    ThrowingMove(ThrowingMove&& /*other*/) noexcept(false) {}
    ThrowingMove& operator=(ThrowingMove const& /*other*/) noexcept = default;
    ThrowingMove& operator=(ThrowingMove&& /*other*/) noexcept(false) { return *this; }
    ~ThrowingMove() = default;
};
static_assert(BlockDistribution<BlockOf<double>>);
static_assert(!BlockDistribution<BlockOf<ThrowingDefault>>);
static_assert(!BlockDistribution<BlockOf<ThrowingMove>>);

// Handing out an iterator copies the distribution and then moves it, so a
// distribution whose move can throw makes those operations potentially
// throwing even if its copy cannot.
struct ThrowingMoveDist : BlockOf<double> {
    ThrowingMoveDist() = default;
    ThrowingMoveDist(ThrowingMoveDist const& /*other*/) noexcept = default;
    ThrowingMoveDist(ThrowingMoveDist&& /*other*/) noexcept(false) {}
    ThrowingMoveDist& operator=(ThrowingMoveDist const& /*other*/) = delete;
    ThrowingMoveDist& operator=(ThrowingMoveDist&& /*other*/) = delete;
    ~ThrowingMoveDist() = default;
};
static_assert(BlockDistribution<ThrowingMoveDist>);
// NOLINTEND(cppcoreguidelines-special-member-functions,modernize-use-equals-default,cert-oop54-cpp,bugprone-unsafe-to-allow-exceptions)
using ThrowingMoveView =
    decltype(rviews::samples(PhiloxStream{1}, std::declval<ThrowingMoveDist>(), 10));
using ThrowingMoveIter = ThrowingMoveView::Iterator;
static_assert(!noexcept(std::declval<ThrowingMoveView const&>().begin()));
static_assert(!noexcept(std::declval<ThrowingMoveView const&>().end()));
static_assert(!noexcept(std::declval<ThrowingMoveIter&>()++));
static_assert(!noexcept(std::declval<ThrowingMoveIter const&>() + 1));
using UniformView = decltype(rviews::samples(PhiloxStream{1}, Uniform<>{}, 10));
static_assert(noexcept(std::declval<UniformView const&>().begin()));
static_assert(noexcept(std::declval<UniformView::Iterator const&>() + 1));

// A sampler that returns a reference to its own member: views must still
// yield prvalues.
struct ConstantRef {
    double value = 1.5;
    [[nodiscard]] double const& operator()(PhiloxRng& /*rng*/) const noexcept { return value; }
};
static_assert(StreamDistribution<ConstantRef>);
static_assert(
    std::same_as<
        std::ranges::range_reference_t<decltype(rviews::samples(PhiloxStream{1}, ConstantRef{}))>,
        double>);
static_assert(std::same_as<std::ranges::range_reference_t<
                               decltype(rviews::samples(PhiloxStream{1}, ConstantRef{}, 10))>,
                           double>);

int failures = 0;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

void expect(bool ok, std::string_view msg) {
    if (!ok) {
        std::println("FAILED: {}", msg);
        ++failures;
    }
}

void check_stream_access() {
    PhiloxStream const s{42U, 0x12345678U, 99ULL};
    expect(s.seed() == 42U, "PhiloxStream::seed");
    expect(s.key_hi() == 0x12345678U, "PhiloxStream::key_hi");
    expect(s.key() == SHiP::random::Key{42U, 0x12345678U}, "PhiloxStream::key");
    expect(s.substream() == 99ULL, "PhiloxStream::substream");

    PhiloxStream const sib = s.with_substream(100ULL);
    expect(sib.key() == s.key() && sib.substream() == 100ULL, "PhiloxStream::with_substream");
    expect(sib != s, "sibling stream differs");

    // Block transforms match element-wise random access bit-for-bit.
    auto const ub = s.uniform_block(3U);
    auto const ubr = s.uniform_block(3U, -2.5, 7.5);
    for (std::size_t i = 0; i < 4; ++i) {
        expect(ub.at(i) == s.uniform_at(12ULL + i), "uniform_block matches uniform_at");
        expect(ubr.at(i) == s.uniform_at(12ULL + i, -2.5, 7.5),
               "ranged uniform_block matches uniform_at");
    }
    auto const u53b = s.uniform53_block(3U);
    auto const u53br = s.uniform53_block(3U, 1.0, 2.0);
    for (std::size_t i = 0; i < 2; ++i) {
        expect(u53b.at(i) == s.uniform53_at(6ULL + i), "uniform53_block matches uniform53_at");
        expect(u53br.at(i) == s.uniform53_at(6ULL + i, 1.0, 2.0),
               "ranged uniform53_block matches uniform53_at");
    }
}

void check_stream_splitting() {
    PhiloxStream const s{42U, 0x12345678U, 99ULL};

    // Domain separation: data (0) vs fork()/split (1) vs fold_in (2,3) vs sample_base (4).
    PhiloxStream const forked = s.fork();
    PhiloxStream const sampled = s.sample_base();
    PhiloxStream const folded0 = s.fold_in(0ULL);
    PhiloxStream const folded1 = s.fold_in(1ULL);
    expect(s.block(0) != forked.block(0), "fork() domain-separated from data");
    expect(s.block(0) != sampled.block(0), "sample_base() domain-separated from data");
    expect(forked.block(0) != sampled.block(0), "sample_base() domain-separated from fork()");
    expect(s.block(0) != folded0.block(0), "fold_in(0) domain-separated from data");
    expect(forked.block(0) != folded0.block(0), "fold_in(0) domain-separated from fork()");
    expect(sampled.block(0) != folded0.block(0), "fold_in(0) domain-separated from sample_base()");
    expect(folded0 != folded1, "fold_in(0) != fold_in(1)");
    expect(s.fold_in(1ULL).fold_in(2ULL) != s.fold_in(2ULL).fold_in(1ULL),
           "fold_in is non-commutative");
    expect(s.with_substream(1ULL).fold_in(7ULL) != s.with_substream(2ULL).fold_in(7ULL),
           "fold_in absorbs substream");

    // Prefix stability, fork()==split[0], and separation between split() and samples(Poisson).
    auto const small_split = rviews::split(s, 10);
    auto const large_split = rviews::split(s, 100);
    expect(small_split[0] == forked, "fork() equals views::split()[0]");
    for (std::ptrdiff_t i = 0; i < 10; ++i) {
        expect(small_split[i] == large_split[i], "split() is prefix-stable");
    }
    auto const sample_pois = rviews::samples(s, Poisson{1000.0}, 10);
    bool all_same = true;
    for (std::ptrdiff_t i = 0; i < 10; ++i) {
        all_same = all_same && (sample_pois[i] == Poisson{1000.0}.from(small_split[i]));
    }
    expect(!all_same, "samples(s, Poisson) is disjoint from views::split(s)");

    std::set<Block> seen_blocks;
    for (PhiloxStream const event_s : rviews::split(s, 4)) {
        for (PhiloxStream const track_s : rviews::split(event_s, 4)) {
            for (PhiloxStream const hit_s : rviews::split(track_s, 4)) {
                auto const [it, inserted] = seen_blocks.insert(hit_s.block(0));
                expect(inserted, "nested split produces unique blocks");
            }
        }
    }

    // Unbounded split composes directly with std::views::zip.
    std::array<int, 5> const items{10, 20, 30, 40, 50};
    std::ptrdiff_t idx = 0;
    for (auto const [item, child] : std::views::zip(items, rviews::split(s))) {
        expect(item == items.at(static_cast<std::size_t>(idx)), "zip item matches");
        expect(child == small_split[idx], "unbounded split matches bounded split");
        ++idx;
    }
}

template <typename View>
void check_random_access_algebra(View const& v, std::string_view name) {
    expect(!v.empty(), name);
    expect(v.size() >= 9U, name);

    // Default-constructed iterator + copy/move assignment.
    using Iter = decltype(v.begin());
    Iter default_it{};
    Iter it = v.begin();
    default_it = it;
    expect(default_it == it, name);
    Iter moved_it{};
    moved_it = std::move(default_it);
    expect(moved_it == it, name);

    // Forward, postfix, backward, +=, -=, +, -, [], <=>.
    auto const v0 = *it;
    expect(v0 == v[0], name);
    auto const post_inc = it++;
    expect(*post_inc == v[0] && *it == v[1], name);
    auto const post_dec = it--;
    expect(*post_dec == v[1] && *it == v[0], name);

    expect(it[0] == v[0] && it[2] == v[2] && it[7] == v[7], name);
    it += 5;
    expect(*it == v[5], name);
    expect((it - v.begin()) == 5, name);
    expect(v.begin() < it && it <= v.end(), name);
    auto const it_plus = it + 3;
    auto const plus_it = 3 + it;
    expect(it_plus == plus_it && *it_plus == v[8], name);
    auto const it_minus = it_plus - 4;
    expect(*it_minus == v[4], name);
    it -= 5;
    expect(it == v.begin() && *it == v[0], name);

    // --end() reaches the last element cleanly.
    auto last = v.end();
    --last;
    expect(*last == v[static_cast<std::ptrdiff_t>(v.size()) - 1], name);
}

void check_views_and_fill() {
    PhiloxStream const s{2026U, 0xCAFEBABEU, 5ULL};

    // Iterator algebra on both families of views.
    check_random_access_algebra(rviews::blocks(s, 12), "views::blocks");
    check_random_access_algebra(rviews::split(s, 12), "views::split");
    check_random_access_algebra(rviews::words(s, 12), "views::words");
    check_random_access_algebra(rviews::uniforms(s, 12), "views::uniforms");
    check_random_access_algebra(rviews::uniforms53(s, 12), "views::uniforms53");
    check_random_access_algebra(rviews::samples(s, Gaussian{1.0, 2.0}, 12),
                                "views::samples(Gauss)");
    check_random_access_algebra(rviews::samples(s, Gaussian53{1.0, 2.0}, 12),
                                "views::samples(Gauss53)");
    check_random_access_algebra(rviews::samples(s, GammaWH{2.5, 3.0}, 12), "views::samples(Gamma)");
    check_random_access_algebra(rviews::samples(s, BetaApprox{2.0, 5.0}, 12),
                                "views::samples(Beta)");
    check_random_access_algebra(rviews::samples(s, Poisson{12.5}, 12), "views::samples(Poisson)");

    // Capturing lambda works with CopyableBox (both bounded and unbounded).
    double const scale = 3.5;
    auto const custom = [scale](PhiloxRng& rng) { return scale * SHiP::random::uniform(rng); };
    check_random_access_algebra(rviews::samples(s, custom, 12), "views::samples(lambda)");

    // Empty bounded views (count == 0).
    auto const empty_u = rviews::uniforms(s, 0);
    expect(empty_u.empty() && empty_u.begin() == empty_u.end(), "empty BlockSampleView");
    auto const empty_b = rviews::blocks(s, 0);
    expect(empty_b.empty() && empty_b.begin() == empty_b.end(), "empty transformed view");

    // Unbounded views with std::views::take match bounded views bit-for-bit.
    expect(std::ranges::equal(rviews::blocks(s) | std::views::take(10), rviews::blocks(s, 10)),
           "unbounded blocks matches bounded");
    expect(std::ranges::equal(rviews::words(s) | std::views::take(17), rviews::words(s, 17)),
           "unbounded words matches bounded");
    expect(std::ranges::equal(rviews::uniforms(s) | std::views::take(17), rviews::uniforms(s, 17)),
           "unbounded uniforms matches bounded");
    expect(
        std::ranges::equal(rviews::uniforms53(s) | std::views::take(17), rviews::uniforms53(s, 17)),
        "unbounded uniforms53 matches bounded");
    expect(std::ranges::equal(rviews::samples(s, GammaWH{3.0}) | std::views::take(10),
                              rviews::samples(s, GammaWH{3.0}, 10)),
           "unbounded GammaWH matches bounded");

    // Borrowed range: std::ranges::max_element does not return std::ranges::dangling.
    auto const max_it = std::ranges::max_element(rviews::uniforms(s, 32));
    expect(*max_it >= 0.0 && *max_it < 1.0, "borrowed_range max_element");
}

void check_block_cache() {
    PhiloxStream const s{2026U, 0xCAFEBABEU, 5ULL};

    // In-order iteration evaluates each block once and moves on to the next.
    int evaluated = 0;
    auto const view = rviews::samples(s, CountingUniform{&evaluated}, 16);
    std::vector<double> seen;
    for (double const u : view) {
        seen.push_back(u);
    }
    expect(evaluated == 4, "16 values in order evaluate 4 blocks");
    expect(std::ranges::equal(seen, rviews::uniforms(s, 16)),
           "cached blocks give the right values");
    check_random_access_algebra(view, "views::samples(CountingUniform)");

    std::vector<double> filled(16);
    SHiP::random::fill(filled, s, CountingUniform{&evaluated});
    expect(filled == seen, "fill(CountingUniform) matches view");

    // The end of the stream can be reached from its last element.
    auto const check_end = [&](auto const& unbounded, std::uint64_t size, std::string_view name) {
        auto it = unbounded.begin() + static_cast<std::ptrdiff_t>(size - 1ULL);
        auto const last = *it;
        ++it;
        expect(it - unbounded.begin() == static_cast<std::ptrdiff_t>(size), name);
        --it;
        expect(*it == last, name);
    };
    check_end(rviews::words(s), 1ULL << 34U, "end of words");
    check_end(rviews::uniforms(s), 1ULL << 34U, "end of uniforms");
    check_end(rviews::uniforms53(s), 1ULL << 33U, "end of uniforms53");
    check_end(rviews::samples(s, Gaussian{}), 1ULL << 34U, "end of Gaussian samples");
}

void check_fill_parity() {
    PhiloxStream const s{2026U, 0xCAFEBABEU, 5ULL};

    // fill() vs views::* bit-identity across all block remainders (0, 1, 2, 3, 4, 5, 7, 16, 17).
    for (std::size_t const n : {0uz, 1uz, 2uz, 3uz, 4uz, 5uz, 7uz, 16uz, 17uz}) {
        std::vector<std::uint32_t> wbuf(n);
        SHiP::random::fill(wbuf, s);
        expect(std::ranges::equal(wbuf, rviews::words(s, n)), "fill(words) matches view");

        std::vector<double> dbuf(n);
        constexpr Uniform ur{-3.0, 7.5};
        SHiP::random::fill(dbuf, s, ur);
        expect(std::ranges::equal(dbuf, rviews::samples(s, ur, n)), "fill(Uniform) matches view");

        constexpr Uniform53 u53r{1.0, 2.0};
        SHiP::random::fill(dbuf, s, u53r);
        expect(std::ranges::equal(dbuf, rviews::samples(s, u53r, n)),
               "fill(Uniform53) matches view");

        constexpr Gaussian g{10.0, 0.5};
        SHiP::random::fill(dbuf, s, g);
        expect(std::ranges::equal(dbuf, rviews::samples(s, g, n)), "fill(Gaussian) matches view");

        constexpr Gaussian53 g53{-3.0, 2.0};
        SHiP::random::fill(dbuf, s, g53);
        expect(std::ranges::equal(dbuf, rviews::samples(s, g53, n)),
               "fill(Gaussian53) matches view");

        GammaWH const gam{2.5, 3.0};
        SHiP::random::fill(dbuf, s, gam);
        expect(std::ranges::equal(dbuf, rviews::samples(s, gam, n)), "fill(GammaWH) matches view");

        BetaApprox const bet{2.0, 5.0};
        SHiP::random::fill(dbuf, s, bet);
        expect(std::ranges::equal(dbuf, rviews::samples(s, bet, n)),
               "fill(BetaApprox) matches view");

        std::vector<std::int64_t> pbuf(n);
        Poisson const pois{12.5};
        SHiP::random::fill(pbuf, s, pois);
        expect(std::ranges::equal(pbuf, rviews::samples(s, pois, n)), "fill(Poisson) matches view");
    }
}

void check_expected_factories_and_errors() {
    double const nan = std::numeric_limits<double>::quiet_NaN();
    double const inf = std::numeric_limits<double>::infinity();

    // Uniform::create (including infinite span overflow check)
    auto const u_ok = Uniform<>::create(-1.0, 2.0);
    expect(u_ok.has_value() && u_ok->lo() == -1.0 && u_ok->hi() == 2.0 && u_ok->span() == 3.0,
           "Uniform::create valid");
    expect(Uniform<>::create(2.0, 1.0).error() == DistributionError::InvalidBounds,
           "Uniform::create lo > hi");
    expect(Uniform<>::create(nan, 1.0).error() == DistributionError::InvalidBounds,
           "Uniform::create NaN");
    expect(Uniform<>::create(0.0, inf).error() == DistributionError::InvalidBounds,
           "Uniform::create inf");
    expect(Uniform<>::create(-1.7e308, 1.7e308).error() == DistributionError::InvalidBounds,
           "Uniform::create infinite span");

    // Gaussian::create
    auto const g_ok = Gaussian<>::create(5.0, 2.0);
    expect(g_ok.has_value() && g_ok->mean() == 5.0 && g_ok->sigma() == 2.0,
           "Gaussian::create valid");
    expect(Gaussian<>::create(nan, 1.0).error() == DistributionError::InvalidMean,
           "Gaussian::create NaN mean");
    expect(Gaussian<>::create(0.0, -1.0).error() == DistributionError::InvalidSigma,
           "Gaussian::create negative sigma");
    expect(Gaussian<>::create(0.0, nan).error() == DistributionError::InvalidSigma,
           "Gaussian::create NaN sigma");

    // GammaWH::create & throwing ctor
    auto const gam_ok = GammaWH<>::create(2.5, 3.0);
    expect(gam_ok.has_value() && gam_ok->alpha() == 2.5 && gam_ok->scale() == 3.0,
           "GammaWH::create valid");
    expect(GammaWH<>::create(0.5).error() == DistributionError::InvalidAlpha,
           "GammaWH::create alpha < 1");
    expect(GammaWH<>::create(nan).error() == DistributionError::InvalidAlpha,
           "GammaWH::create NaN alpha");
    expect(GammaWH<>::create(2.0, -1.0).error() == DistributionError::InvalidScale,
           "GammaWH::create negative scale");
    expect(GammaWH<>::create(2.0, nan).error() == DistributionError::InvalidScale,
           "GammaWH::create NaN scale");

    auto const throws_invalid = [](std::invocable auto fn) {
        try {
            fn();
        } catch (std::invalid_argument const&) {
            return true;
        }
        return false;
    };
    expect(throws_invalid([] { static_cast<void>(GammaWH{0.5}); }), "GammaWH(0.5) throws");
    expect(throws_invalid([&] { static_cast<void>(GammaWH{nan}); }), "GammaWH(NaN) throws");
    expect(throws_invalid([] { static_cast<void>(GammaWH{2.0, -0.1}); }),
           "GammaWH negative scale throws");

    // BetaApprox::create & throwing ctor
    auto const bet_ok = BetaApprox<>::create(2.0, 5.0);
    expect(bet_ok.has_value() && bet_ok->alpha() == 2.0 && bet_ok->zeta() == 5.0,
           "BetaApprox::create valid");
    expect(BetaApprox<>::create(0.5, 2.0).error() == DistributionError::InvalidAlpha,
           "BetaApprox::create alpha < 1");
    expect(BetaApprox<>::create(2.0, 0.5).error() == DistributionError::InvalidZeta,
           "BetaApprox::create zeta < 1");
    expect(throws_invalid([] { static_cast<void>(BetaApprox{0.5, 2.0}); }),
           "BetaApprox bad alpha throws");
    bool zeta_msg_ok = false;
    try {
        static_cast<void>(BetaApprox{2.0, 0.5});
    } catch (std::invalid_argument const& err) {
        zeta_msg_ok = std::string_view{err.what()}.contains("zeta");
    }
    expect(zeta_msg_ok, "BetaApprox bad zeta throws message mentioning zeta");

    // Equality & PhiloxStream::from() helpers
    PhiloxStream const s{77U};
    expect(*gam_ok == GammaWH{2.5, 3.0}, "GammaWH equality");
    expect(*bet_ok == BetaApprox{2.0, 5.0}, "BetaApprox equality");
    PhiloxRng r1{s};
    expect(gam_ok->from(s) == (*gam_ok)(r1), "GammaWH::from matches cursor");
    PhiloxRng r2{s};
    expect(bet_ok->from(s) == (*bet_ok)(r2), "BetaApprox::from matches cursor");
}

// scale * alpha is computed once, so it has to be finite as well.
void check_gamma_scale_overflow() {
    double const inf = std::numeric_limits<double>::infinity();
    double const max = std::numeric_limits<double>::max();
    expect(GammaWH<>::create(2.0, inf).error() == DistributionError::InvalidScale,
           "GammaWH::create infinite scale");
    expect(GammaWH<>::create(2.0, max).error() == DistributionError::InvalidScale,
           "GammaWH::create overflowing scale * alpha");
    expect(GammaWH<>::create(1.0, max).has_value(), "GammaWH::create largest scale");
    bool thrown = false;
    try {
        static_cast<void>(GammaWH{2.0, max});
    } catch (std::invalid_argument const&) {
        thrown = true;
    }
    expect(thrown, "GammaWH overflowing scale * alpha throws");
}

void check_multithreaded_determinism() {
    PhiloxStream const root{20261214U, 0x74687264U, 1ULL};
    constexpr std::size_t kThreads = 8;
    constexpr std::size_t kPerThread = 256;
    constexpr std::size_t kTotal = kThreads * kPerThread;

    Gaussian const gdist{3.0, 1.5};
    GammaWH const gamdist{4.0, 2.0};
    BetaApprox const betdist{3.0, 5.0};
    Poisson const pdist{42.0};

    // Single-threaded reference.
    std::vector<double> ref_gauss(kTotal);
    std::vector<double> ref_gamma(kTotal);
    std::vector<double> ref_beta(kTotal);
    std::vector<std::int64_t> ref_pois(kTotal);
    SHiP::random::fill(ref_gauss, root, gdist);
    SHiP::random::fill(ref_gamma, root, gamdist);
    SHiP::random::fill(ref_beta, root, betdist);
    SHiP::random::fill(ref_pois, root, pdist);

    // Concurrent evaluation sharing the exact same const PhiloxStream, distributions, and views.
    auto const gauss_view = rviews::samples(root, gdist, kTotal);
    auto const gamma_view = rviews::samples(root, gamdist, kTotal);
    auto const beta_view = rviews::samples(root, betdist, kTotal);
    auto const pois_view = rviews::samples(root, pdist, kTotal);

    std::vector<double> mt_gauss(kTotal);
    std::vector<double> mt_gamma(kTotal);
    std::vector<double> mt_beta(kTotal);
    std::vector<std::int64_t> mt_pois(kTotal);

    {
        std::vector<std::jthread> workers;
        workers.reserve(kThreads);
        for (std::size_t t = 0; t < kThreads; ++t) {
            workers.emplace_back([&, t] {
                auto const begin_i = static_cast<std::ptrdiff_t>(t * kPerThread);
                auto const end_i = static_cast<std::ptrdiff_t>((t + 1) * kPerThread);
                // Iterate chunk via local iterators (exercises BlockSampleView caching)
                // and random-access indexing concurrently on the shared const views.
                auto git = gauss_view.begin() + begin_i;
                for (std::ptrdiff_t i = begin_i; i < end_i; ++i, ++git) {
                    auto const ui = static_cast<std::size_t>(i);
                    mt_gauss[ui] = *git;
                    mt_gamma[ui] = gamma_view[i];
                    mt_beta[ui] = beta_view[i];
                    mt_pois[ui] = pois_view[i];
                }
            });
        }
    }

    expect(mt_gauss == ref_gauss, "multi-threaded Gaussian view is bit-identical");
    expect(mt_gamma == ref_gamma, "multi-threaded GammaWH view is bit-identical");
    expect(mt_beta == ref_beta, "multi-threaded BetaApprox view is bit-identical");
    expect(mt_pois == ref_pois, "multi-threaded Poisson view is bit-identical");
}

void check_statistical_moments() {
    constexpr std::size_t kSamples = 100000;
    PhiloxStream const root{987654U, 0x53544154U, 0ULL};

    auto const check_moments = [&](std::string_view name, std::vector<double> const& xs,
                                   double want_mean, double want_var) {
        auto const n = static_cast<double>(xs.size());
        double const sum = std::accumulate(xs.begin(), xs.end(), 0.0);
        double const mean = sum / n;
        double sq = 0.0;
        for (double const x : xs) {
            double const d = x - mean;
            sq += d * d;
        }
        double const var = sq / (n - 1.0);
        double const mean_tol = 5.0 * std::sqrt(want_var / n);
        // Loose 6-sigma bound on variance (normal-like kurtosis upper bound).
        double const var_tol = 6.0 * want_var * std::sqrt(3.0 / n);
        // Written as !(... <= tol) so that a NaN fails the check.
        if (!(std::abs(mean - want_mean) <= mean_tol)) {
            std::println("FAILED: {} mean = {}, expected {} +/- {}", name, mean, want_mean,
                         mean_tol);
            ++failures;
        }
        if (!(std::abs(var - want_var) <= var_tol)) {
            std::println("FAILED: {} var = {}, expected {} +/- {}", name, var, want_var, var_tol);
            ++failures;
        }
    };

    std::vector<double> buf(kSamples);

    // Uniform(-2, 4): mean = 1, var = 36 / 12 = 3.
    SHiP::random::fill(buf, root.fold_in(1), Uniform{-2.0, 4.0});
    check_moments("Uniform(-2, 4)", buf, 1.0, 3.0);

    // Paired Gaussian(10, 2.5) at Bits32 and Bits53: mean = 10, var = 6.25.
    SHiP::random::fill(buf, root.fold_in(2), Gaussian{10.0, 2.5});
    check_moments("Gaussian(10, 2.5) Bits32", buf, 10.0, 6.25);
    SHiP::random::fill(buf, root.fold_in(3), Gaussian53{10.0, 2.5});
    check_moments("Gaussian(10, 2.5) Bits53", buf, 10.0, 6.25);

    // GammaWH(alpha=10, scale=2): mean = 20, var = 40.
    SHiP::random::fill(buf, root.fold_in(4), GammaWH{10.0, 2.0});
    check_moments("GammaWH(10, 2)", buf, 20.0, 40.0);

    // BetaApprox(alpha=10, zeta=20): mean = 1/3, var = (10*20)/(30^2 * 31).
    SHiP::random::fill(buf, root.fold_in(5), BetaApprox{10.0, 20.0});
    check_moments("BetaApprox(10, 20)", buf, 10.0 / 30.0, 200.0 / (900.0 * 31.0));

    // BetaApprox53(alpha=12, zeta=8): mean = 0.6, var = 96/(400 * 21).
    SHiP::random::fill(buf, root.fold_in(6), BetaApprox53{12.0, 8.0});
    check_moments("BetaApprox53(12, 8)", buf, 12.0 / 20.0, 96.0 / (400.0 * 21.0));
}

}  // namespace

int main() {
    check_stream_access();
    check_stream_splitting();
    check_views_and_fill();
    check_block_cache();
    check_fill_parity();
    check_expected_factories_and_errors();
    check_gamma_scale_overflow();
    check_multithreaded_determinism();
    check_statistical_moments();

    if (failures == 0) {
        std::println("all functional, range, concurrency, and statistical checks passed");
    }
    return failures == 0 ? 0 : 1;
}
