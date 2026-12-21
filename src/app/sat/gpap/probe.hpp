#pragma once

#include <cstdint>

#include <gpap/gpap.h>

#include "app/sat/gpap/gpap_options.hpp"
#include "app/sat/gpap/probe_call.hpp"
#include "app/sat/gpap/strategy.hpp"
#include "util/logger.hpp"

// Failed-literal probing ("probe" in -gpap-work): GPAP's failed-literal fixpoint. Every literal the root leaves free
// is assumed, and the negation of each one whose propagation conflicts is a unit, which GPAP folds into the root and
// which goes into the found box; until no literal fails. A call takes at most -gpap-probe-seconds: a GPAP call cannot
// be cancelled, so the budget bounds how long a job's end waits for one.
class GpapProbe final : public GpapStrategy
{
public:
    using Options = GpapProbeOptions;
    // Its calls (one, and more once a budget cut one or the engine grew stronger), the calls their budget cut short,
    // and whether the last one was reached (no literal the root leaves free fails); the literals probed, the units
    // found (each handed out once), the implications the probes derived and the time in GPAP's calls.
    struct Stats {
        int64_t fixpoints = 0, fixpointCuts = 0, fixpointProbes = 0, units = 0, implications = 0;
        bool fixpointDone = false;
        double fixpointSeconds = 0;
    };

    explicit GpapProbe(const Options &options) : _opts(options) {}
    const char *name() const override { return "probe"; }
    const char *task() const override { return "probing for failed literals"; }
    const Options &options() const { return _opts; }
    const Stats &stats() const { return _stats; }

    // Due the first time; again while its budget cut the last call and that call still found a unit, since the next
    // one starts from the stronger root (one that found none would only probe the same literals again); and once the
    // engine grew stronger since its last call ended (a stronger root can make literals fail that did not).
    bool due(const GpapRound &round) const override
    {
        if (!_ran) return true;
        if (!_stats.fixpointDone && _gained) return true;
        return round.engine.version() != _version;
    }

    gpap_status run(GpapRound &round, const char *&step) override
    {
        GpapEngine &engine = round.engine;
        _ran = true;
        _stats.fixpoints++;
        gpap_probe_options o{};
        o.seconds = _opts.seconds;
        o.max_tuples = _opts.probes;
        GpapProbeCall call;
        gpap_status st = call.begin(engine);
        gpap_probe *p = nullptr;
        if (st == GPAP_OK) st = gpap_probe_fixpoint(engine.handle(), &o, &p);
        if (st == GPAP_OK) st = call.end(p, 1);
        const bool unsat = call.stats.stop == GPAP_PROBE_UNSAT;
        if (unsat) engine.markUnsat();
        if (st == GPAP_OK && !unsat) st = engine.readRoot();
        if (st != GPAP_OK) return st;
        _version = engine.version();   // the root it gained itself does not make it due again
        _stats.fixpointProbes += call.stats.probed;
        _stats.fixpointSeconds += call.seconds;
        _stats.fixpointDone = call.stats.exhausted == 1;
        _stats.fixpointCuts += _stats.fixpointDone || unsat ? 0 : 1;   // the units' conflict ends a call too
        _gained = call.stats.conflicts > 0;
        _stats.implications += call.implications;
        int64_t units = 0;
        for (int32_t lit : call.tuples) {
            const int unit = -lit;
            units += round.found.add(&unit, 1) ? 1 : 0;
        }
        _stats.units += units;
        LOG(V2_INFO, "[GPAP] fixpoint: %lld literals probed in %.3f s (%.2fM/s), %.1fM implications (%.1fM/s); "
                     "%lld failed, %lld new units; %s; the root sets %lld of %d variables; %s\n",
            (long long) call.stats.probed, call.seconds, GpapProbeCall::rate(call.stats.probed, call.seconds),
            call.implications / 1e6, GpapProbeCall::rate(call.implications, call.seconds),
            (long long) call.stats.conflicts, (long long) units,
            unsat ? "the formula's units conflict" : (_stats.fixpointDone ? "reached" : "cut short"),
            (long long) engine.rootSet(), engine.vars(), call.traffic().c_str());
        return GPAP_OK;
    }

private:
    const Options _opts;
    Stats _stats;
    bool _ran = false;      // it ran
    bool _gained = false;   // its last call found a unit
    int64_t _version = 0;   // the engine's version when its last call ended
};
