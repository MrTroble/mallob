#pragma once

#include <gpap/gpap.h>

#include "app/sat/gpap/engine.hpp"
#include "app/sat/gpap/found.hpp"
#include "mgi/DeferredAPI.hpp"

// What a round hands each of GPAP's strategies.
struct GpapRound {
    GpapEngine &engine;
    mgi::span<const int> shared;   // the shared clauses the round took, zero-terminated
    GpapFound &found;              // where what a strategy finds goes
};

// One way of finding clauses with GPAP's engine. Each round runs the strategies of its work (gpap/work.hpp), in
// order: each one that is due, while the engine is open, its root does not conflict and the job runs on. A strategy
// never calls another one or mallob: it learns what others did through the engine (its version and its root), and
// puts what it finds into the round's found box. The round thread makes every call.
class GpapStrategy
{
public:
    virtual ~GpapStrategy() = default;
    // Its name in -gpap-work.
    virtual const char *name() const = 0;
    // What it does, for the message when it fails ("probing for failed literals").
    virtual const char *task() const = 0;
    // Whether this round runs it.
    virtual bool due(const GpapRound &round) const = 0;
    // Runs it. A GPAP call that fails returns its status, and `step` (task() at first) may say more precisely what
    // failed; it may also throw. Either way the round ends GPAP for the job.
    virtual gpap_status run(GpapRound &round, const char *&step) = 0;
};
