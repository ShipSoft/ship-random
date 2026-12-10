<!--
SPDX-FileCopyrightText: 2026 CERN for the benefit of the SHiP Collaboration

SPDX-License-Identifier: LGPL-3.0-or-later
-->

# ship-random

Random number helpers shared by the SHiP software: the simulation
([aegir](https://github.com/ShipSoft/aegir) and
[aegir-genie](https://github.com/ShipSoft/aegir-genie)), digitisation
([Shannon](https://github.com/ShipSoft/Shannon)) and reconstruction
([Trout](https://github.com/ShipSoft/Trout)). Each of these used to carry its
own copy of the same generator class. They now take it from here.

It is header-only and depends only on
[Random123](https://github.com/DEShawResearch/random123).

## Documentation

- User documentation is on the [ship-random page](https://shipsoft.github.io/Documentation/ship-random/) of the SHiP software documentation.
- An [automatic class reference](https://shipsoft.github.io/ship-random/) is built using Doxygen from comments in the C++ code.

## `SHiP::random::PhiloxRng`

A counter-based generator built on Random123's Philox 4x32. It has no shared
state: a job seeds a fresh instance per event (or per spill, hit, …) from
the seed, a stream key and a counter offset, so results are reproducible and
the same whatever the number of threads.

```cpp
#include <SHiP/random/philox_rng.hpp>

// seed, stream key, sub-stream (e.g. the event number)
SHiP::random::PhiloxRng rng{seed, 0xBEEFCAFE, event_number};
double const u = rng.uniform();            // [0, 1), 32-bit resolution
double const x = rng.uniform(-1.0, 1.0);   // [lo, hi)
double const t = rng.uniform53(0.0, 5e9);  // [lo, hi), full double resolution
double const g = rng.gaussian(0.0, 1.0);   // mean, sigma
```

Use a different stream key for each independent purpose (each generator,
each detector) so that their sequences are uncorrelated even with the same
seed.

The numbers drawn are part of the physics output of every package that uses
this class. `tests/philox_rng_test.cpp` pins the first draws: they match, bit
for bit, the copies the packages used before. `tests/stream_pin_test.cpp` pins
every draw method over long runs, for 84 seed, key and sub-stream combinations.
A change that alters them changes simulated, digitised and reconstructed
events, and needs a new minor version. The uniform draws are bit-identical across
platforms and compiler flags: every multiply-add in the header is a `std::fma`,
so aarch64, x86-64 and `-march=native` builds round the same way. `gaussian`
and the distributions built on it also go through `std::log` and `std::cos`,
which can differ in the last bit between maths libraries.

`PhiloxRng` also meets the standard `UniformRandomBitGenerator` requirements,
so it can drive `std::shuffle`, `std::sample` or the `<random>` distributions:

```cpp
std::ranges::shuffle(hits, rng);
std::poisson_distribution<int> n_photons{mean};
int const n = n_photons(rng);
```

Each call to `rng()` returns the next raw 32-bit Philox word, the same word
`uniform()` would have used. The words are reproducible, but the standard
library chooses the algorithm that turns them into a shuffle or a Poisson
deviate, so the results can differ between libstdc++ and libc++. Use the
member draw methods, or the functions below, where the output has to match
across platforms.

## Draws from any generator

The free functions in `SHiP/random/uniform.hpp` and `SHiP/random/poisson.hpp`
take any generator whose words fill 32 or 64 bits (the
`SHiP::random::FullWordGenerator` concept): `PhiloxRng`, `std::mt19937`,
`std::mt19937_64` and the like. They turn the words into numbers themselves,
so unlike `std::generate_canonical` and the `<random>` distributions they give
the same results with every standard library.

```cpp
#include <SHiP/random/poisson.hpp>

double const u = SHiP::random::uniform(rng);              // [0, 1), 32 bits
double const v = SHiP::random::uniform53(rng);            // [0, 1), 53 bits
std::int64_t const n = SHiP::random::poisson(rng, 42.5);  // mean
```

For a `PhiloxRng`, `uniform(rng)` draws exactly what `rng.uniform()` would,
and `uniform53(rng)` what `rng.uniform53()` would, as long as the 53-bit draws
start on an even Philox word (see `uniform.hpp`).

`poisson` draws the Poisson distribution itself, not an approximation, for
every mean from 0 to 10¹⁵: below a mean of 10 it multiplies uniforms (one
draw per count), from 10 on it uses Hörmann's transformed rejection (PTRS,
about 2.5 draws whatever the mean), so it suits photon and photoelectron
counts of any size. Like `gaussian`, it goes through `std::exp` and
`std::log`, but it returns whole counts, which a last-bit difference between
maths libraries changes only in the rare draw that lands on a boundary.

## Using it

With pixi or conda, add `ship-random` from
[`prefix.dev/ship-experiment/stable`](https://prefix.dev/channels/@ship-experiment/stable). In CMake:

```cmake
find_package(SHiPRandom 0.1 REQUIRED)
target_link_libraries(my_target PRIVATE SHiP::Random)
```

## Building

```bash
pixi run test      # configure, build and run the tests
pixi run install   # install into the pixi environment
```

## License

LGPL-3.0-or-later, see [`LICENSE.md`](LICENSE.md).
