#pragma once

#include <cstdint>

// GPAP's options as plain structs, with no GPAP types, so that every build compiles them. mallob's GPU hook fills
// them from mallob's options (GpuClauseInterface::gpapOptions).

// Failed-literal probing (gpap/probe.hpp).
struct GpapProbeOptions {
    double seconds = 10;   // -gpap-probe-seconds: a fixpoint call's budget; 0 lets it finish
    int64_t probes = 0;    // tests: a probe budget for each call (0: only its seconds)
};

// What GPAP's rounds run, and how (AlgoGPAP).
struct GpapOptions {
    GpapProbeOptions probe;
};
