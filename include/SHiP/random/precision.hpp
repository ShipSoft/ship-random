// SPDX-FileCopyrightText: 2026 CERN for the benefit of the SHiP Collaboration
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/// @file
/// @brief The resolution of the uniform draws behind the derived distributions.

#pragma once

#include <cstdint>

namespace SHiP::random {

// Resolution of the uniform draws feeding the derived distributions
// (PhiloxRng's gaussian, gamma_wh and beta_dist_approx, and poisson). Bits32 is
// the historical default and keeps existing digitisation output bit-identical;
// Bits53 uses full double resolution and extends the Box–Muller tail from
// ~6.7σ to ~8.6σ, at the cost of a second word per uniform from 32-bit-word
// generators such as PhiloxRng.
enum class Precision : std::uint8_t { Bits32, Bits53 };

}  // namespace SHiP::random
