<!--
SPDX-FileCopyrightText: 2026 CERN for the benefit of the SHiP Collaboration

SPDX-License-Identifier: LGPL-3.0-or-later
-->

# ship-random

[![codecov](https://codecov.io/gh/ShipSoft/ship-random/graph/badge.svg)](https://codecov.io/gh/ShipSoft/ship-random)

Random number helpers shared by the SHiP software: the simulation
([aegir](https://github.com/ShipSoft/aegir) and
[aegir-genie](https://github.com/ShipSoft/aegir-genie)), digitisation
([Shannon](https://github.com/ShipSoft/Shannon)) and reconstruction
([Trout](https://github.com/ShipSoft/Trout)). Each of these used to carry its
own copy of the same generator class. They now take it from here.

It is a small compiled C++23 library built on
[Random123](https://github.com/DEShawResearch/random123). Random123 is needed
only to build it: the installed headers do not include it, so packages that use
ship-random do not need it.

## Documentation

- User documentation is on the [ship-random page](https://shipsoft.github.io/Documentation/ship-random/) of the SHiP software documentation.
- An [automatic class reference](https://shipsoft.github.io/ship-random/) is built using Doxygen from comments in the C++ code.

## Overview

Philox 4x32 is a counter-based bijection mapping `(counter, key)` to four
32-bit words with no shared or mutable state. `ship-random` exposes this in
modular headers (all pulled in by `<SHiP/random/random.hpp>`):

| Header | Role |
| --- | --- |
| `<SHiP/random/stream.hpp>` | Pure `philox_block()`, block uniform transforms, and the 16-byte immutable `PhiloxStream` with `fork()`, `sample_base()`, and `fold_in()` |
| `<SHiP/random/uniform.hpp>` | `Precision`, `DistributionError`, `FullWordGenerator`, `to_uniform*()`, and generator-agnostic `uniform()` / `uniform53()` |
| `<SHiP/random/distributions.hpp>` | Immutable, precomputed `Uniform`, `Gaussian` (with paired Box–Muller), `GammaWH`, `BetaApprox` (+ `*53` aliases and `std::expected` `create()` factories) |
| `<SHiP/random/poisson.hpp>` | Exact platform-independent `Poisson` / `Poisson53` (Knuth + Hörmann PTRS + Loader saddle-point) and `poisson()` free function |
| `<SHiP/random/views.hpp>` | Lazy C++23 `random_access_range` / `borrowed_range` views (`views::blocks`, `views::words`, `views::split`, `views::uniforms`, `views::samples`) and full-block `fill()` |
| `<SHiP/random/philox_rng.hpp>` | Slim 40-byte stateful `PhiloxRng` (`FullWordGenerator` / `UniformRandomBitGenerator`) cursor over a `PhiloxStream` |
| `<SHiP/random/random.hpp>` | Umbrella header including all of the above |

## Immutable `PhiloxStream` and hierarchical splitting

`SHiP::random::PhiloxStream` is a 16-byte trivially copyable immutable value type:
every method is `const noexcept`, so a single `PhiloxStream` can be shared across
threads without synchronisation.

```cpp
#include <SHiP/random/random.hpp>
#include <ranges>
#include <vector>

namespace rng = SHiP::random;

// seed, stream key, sub-stream (e.g. the event number)
rng::PhiloxStream const event_stream{seed, 0xBEEFCAFEU, event_number};

// Stateless O(1) random access (thread-safe, zero mutable state)
double const u = event_stream.uniform_at(0);
double const t = event_stream.uniform53_at(0, 0.0, 5e9);

// Derive an independent stream per independent purpose via fold_in(tag)
rng::PhiloxStream const calo_stream = event_stream.fold_in(detector_id);
rng::PhiloxStream const hit_root = calo_stream.fold_in(0);
rng::PhiloxStream const pe_root = calo_stream.fold_in(1);
rng::PhiloxStream const noise_root = calo_stream.fold_in(2);

for (auto const [hit, hit_stream] : std::views::zip(hits, rng::views::split(hit_root))) {
    // Each hit gets an independent, reproducible PhiloxStream regardless of thread order.
}

// Full-block contiguous fill (paired Box–Muller: 4 Gaussians per Philox block)
std::vector<double> noise(1024);
rng::fill(noise, noise_root, rng::Gaussian{0.0, 0.5});

// Exact Poisson counts via lazy C++23 views or bulk fill
std::vector<std::int64_t> pe(hits.size());
rng::fill(pe, pe_root, rng::Poisson{42.5});
```

The views of words, uniforms and Gaussian deviates are borrowed ranges, so their
iterators stay valid after the view is gone. `views::blocks`, `views::split` and
`views::samples` of the other distributions are not: keep the view alive while
you use its iterators.

### Domain separation and limits

Each `PhiloxStream` addresses up to $2^{32}$ blocks ($2^{34}$ 32-bit words; use
`views::split()` or `fold_in()` if a task needs more). Counter word 3 separates
domains so different derivation paths from one stream do not alias:

- **Domain `0` (data)**: `block()`, `word()`, `uniform_at()`, `PhiloxRng`,
  `views::blocks`/`words`/`uniforms`, `views::samples` and `fill` for
  `BlockDistribution`s (`Uniform`, `Gaussian`), and `dist.from(stream)`.
- **Domain `1` (`fork()` / `views::split()`)**: `stream.fork()` derives a fresh
  64-bit key in one Philox call and equals `views::split(stream)[0]`; child `i`
  is `stream.fork().with_substream(i)` (0 Philox calls per child).
- **Domains `2`, `3` (`fold_in(tag)`)**: absorbs all 64 bits of `substream()`
  and `tag` into a fresh 64-bit derived key (statistically independent with
  overwhelming probability; birthday bound $\sim 2^{32}$ derived streams).
- **Domain `4` (`sample_base()`)**: used by `views::samples` and `fill` for
  non-block `StreamDistribution`s (`GammaWH`, `BetaApprox`, `Poisson`, custom
  callables), keeping them disjoint from `views::split()`.

Always derive a distinct stream with `fold_in(tag)` whenever two independent
operations consume the same parent stream (e.g., two different `Poisson` draws
or `Uniform` + `Gaussian` on the same event).

## Immutable distributions and `PhiloxRng`

Every distribution (`Uniform`, `Gaussian`, `GammaWH`, `BetaApprox`, `Poisson`,
plus `*53` aliases) precomputes its invariants once at construction, provides
a non-throwing `create(...) -> std::expected<Dist, DistributionError>` factory,
and works with any `FullWordGenerator` (`PhiloxRng`, `std::mt19937`,
`std::mt19937_64`, …):

```cpp
#include <SHiP/random/random.hpp>
#include <algorithm>

namespace rng = SHiP::random;

rng::PhiloxRng cursor{event_stream};
rng::Gaussian const smear{0.0, 1.0};
rng::Poisson const pe_dist{42.5};

double const g = cursor.draw(smear);
auto const [z0, z1] = smear.pair(cursor);     // 2 independent Gaussians, 1 Box–Muller
std::int64_t const n = cursor.draw(pe_dist);  // exact Poisson for any mean in [0, 1e15]
std::ranges::shuffle(hits, cursor);           // standard URBG interop
```

For sequential bulk draws of variable-word distributions (`Poisson`, `GammaWH`,
`BetaApprox`) where random access is not needed, a sequential `PhiloxRng`
cursor avoids evaluating a full Philox block per draw and is therefore cheaper
than child-stream `views::samples` / `fill`.

Free functions `uniform(g)`, `uniform53(g)`, and `poisson(g, mean, precision)`
also work with any `FullWordGenerator` and give the same results with every
standard library (unlike `std::generate_canonical` and `<random>`
distributions).

## Migrating from 0.4.x

Version 0.5.0 slims `PhiloxRng` down to a `FullWordGenerator` cursor and moves
distributions into composable immutable types:

| 0.4.x (`PhiloxRng` member) | 0.5.0 replacement | Stream compatibility |
| --- | --- | --- |
| `rng()` | `rng()` | Bit-identical |
| `rng.uniform()` / `rng.uniform(lo, hi)` | `uniform(rng)` / `rng.draw(Uniform{lo, hi})` | Bit-identical |
| `rng.uniform53()` / `rng.uniform53(lo, hi)` | `uniform53(rng)` / `rng.draw(Uniform53{lo, hi})` | Bit-identical on unmixed streams; straddles blocks when mixed with 32-bit draws |
| `rng.gaussian(m, s)` | `rng.draw(Gaussian{m, s})` (or `pair()` / `fill()`) | Single draw bit-identical; paired `fill()`/`views::samples()` emits 2 deviates per Box–Muller |
| `rng.gamma_wh(a, s)` | `rng.draw(GammaWH{a, s})` | Identical to 0.4.x unless a retry's cosine candidate is rejected and its sine candidate accepted (~1.5×10⁻⁵ of draws at $\alpha = 1$) |
| `rng.beta_dist_approx(a, z)` | `rng.draw(BetaApprox{a, z})` | Uses one Box–Muller pair for both gamma inputs instead of two |
| `poisson(rng, mean)` | `poisson(rng, mean)` or `rng.draw(Poisson{mean})` | New in 0.5.0; identical between free function and `Poisson` object. Counts can differ from development versions of `main` when a 53-bit draw starts on the last word of a block |

A 53-bit draw takes the next two words, even when they lie in different blocks;
0.4.x skipped the last word of a block instead. The two differ only when a
53-bit draw starts on the last word of a block, which takes an odd number of
32-bit draws before it. This also applies to the `*53` distributions and to
`poisson()`, which can mix both widths itself: below a mean of 10⁻⁴ it compares
single words, and from 10⁴ on it always draws 53-bit uniforms.

## Reproducibility

The numbers drawn are part of the physics output of every package that uses
this library. `tests/philox_rng_test.cpp` and `tests/stream_pin_test.cpp` pin
raw words, streams (uniforms and `fork()`/`sample_base()`/`fold_in()`
derivations separately), and every distribution over long runs. Every ranged
multiply-add is written as `std::fma`, so uniform draws are bit-identical
across IEEE-754 binary64 targets (`x86-64`, `aarch64`, `-march=native`) when
compiled without `-ffast-math` or x87 excess precision. Distributions that go
through `std::log`, `std::cos`, `std::sin`, or `std::exp` can differ in the
last bit between maths libraries.

## `SHiP::random::philox_block`

The Philox 4x32-10 block function that `PhiloxRng` draws from, for code
that needs the raw words for a counter and key it lays out itself. It gives
the same output as `r123::Philox4x32{}(ctr, key)`, so callers of Random123
can switch to it without changing their numbers.

```cpp
std::array<std::uint32_t, 4> const words =
    SHiP::random::philox_block({lo, hi, 0, 0}, {seed, stream});
```

## Draws from 32- and 64-bit-word generators

The free functions in `SHiP/random/uniform.hpp` and `SHiP/random/poisson.hpp`
take generators whose words fill 32 or 64 bits (the
`SHiP::random::FullWordGenerator` concept): `PhiloxRng`, `std::mt19937`,
`std::mt19937_64` and the like. Engines with other ranges, such as
`std::minstd_rand` or the `ranlux` engines, do not compile. The functions turn
the words into numbers themselves, so unlike `std::generate_canonical` and the
`<random>` distributions they give the same results with every standard
library.

```cpp
#include <SHiP/random/poisson.hpp>

double const u = SHiP::random::uniform(rng);              // [0, 1), 32 bits
double const v = SHiP::random::uniform53(rng);            // [0, 1), 53 bits
std::int64_t const n = SHiP::random::poisson(rng, 42.5);  // mean
```

`poisson` (like `Poisson`) draws the Poisson distribution itself, not an
approximation, for every mean from 0 to 10¹⁵, so it suits photon and
photoelectron counts of any size. Below a mean of 10⁻⁴ it counts the arrivals of a Poisson process, from
10⁻⁴ to 10 it multiplies uniforms (one draw per count), and from 10 on it uses
Hörmann's transformed rejection (PTRS, about 2.5 draws whatever the mean).
How exact it is depends only on the resolution of the uniforms: with the
default 32-bit uniforms, no count within 4σ of the mean is off by more than
5·10⁻⁶ of its probability, and with `Precision::Bits53` by more than 10⁻⁶,
though counts beyond 4σ can be further off with 32-bit uniforms (P(0) is 0.8%
too high at a mean of 25). To keep within those bounds it draws 53-bit uniforms
from a mean of 10⁴ on whatever the precision asked for, since 32-bit ones would
cover the counts of PTRS unevenly (by 40% at 3σ for a mean of 10¹⁵), and counts
arrivals below 10⁻⁴, deciding whether there is one exactly, since multiplied
32-bit uniforms would give too few non-zero counts (7% too few at 10⁻⁹, none
below 2.3·10⁻¹⁰). Like `Gaussian`, it goes through `std::exp` and `std::log`,
but it returns whole counts, which a last-bit difference between maths
libraries changes only in the rare draw that lands on a boundary.

## Using it

With pixi or conda, add `ship-random` from
[`prefix.dev/ship-experiment/stable`](https://prefix.dev/channels/@ship-experiment/stable). In CMake:

```cmake
find_package(SHiPRandom 0.5 REQUIRED)
target_link_libraries(my_target PRIVATE SHiP::Random)
```

## Building

```bash
pixi run test        # configure, build and run the tests
pixi run install     # install into the pixi environment
pixi run clang-tidy  # run C++ Core Guidelines static analysis
pixi run -e lint lint
```

## License

LGPL-3.0-or-later, see [`LICENSE.md`](LICENSE.md).
