// include/apeiron/viz/Theme.hpp
// ============================================================================
// Apeiron — Viz theme entry points (viz spec §4.7)
// ============================================================================
//
// The 8c groundwork ships the dark baseline (StyleColorsDark + window
// polish); the full §4.7 palette system (named themes, config key) lands
// with the 8d wave.
//
// ============================================================================

#pragma once

namespace apeiron::viz {

/// Dark baseline theme (spec §3.2: "dark theme initialization").
void apply_dark_theme();

} // namespace apeiron::viz
