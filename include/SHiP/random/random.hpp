// SPDX-FileCopyrightText: 2026 CERN for the benefit of the SHiP Collaboration
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/// @file
/// @brief Umbrella header for `SHiP::random`.
///
/// Includes the pure Philox stream core, uniform primitives, slim URBG cursor,
/// immutable precomputed distributions (including exact Poisson), C++23 lazy
/// random-access views, and bulk `fill()`.

#pragma once

#include <SHiP/random/distributions.hpp>
#include <SHiP/random/philox_rng.hpp>
#include <SHiP/random/poisson.hpp>
#include <SHiP/random/stream.hpp>
#include <SHiP/random/uniform.hpp>
#include <SHiP/random/views.hpp>
