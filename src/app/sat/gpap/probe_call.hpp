#pragma once

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include <gpap/gpap.h>

#include "app/sat/gpap/engine.hpp"
#include "util/sys/timer.hpp"

// One call of GPAP's probe API (gpap_probe_*), measured: its wall-clock seconds, the implications its propagations
// derived (GPAP's counters, as GPAP's own miner reports them), what MGI moved meanwhile, and the call's counts and
// conflicting tuples. begin() before the call, end() with what it returned.
struct GpapProbeCall {
    double seconds = 0;
    int64_t implications = 0;
    MgiGpu::Traffic moved;
    gpap_probe_stats stats{};
    std::vector<int32_t> tuples;   // the conflicting tuples, (conflicts, k) row-major

    gpap_status begin(const GpapEngine &engine)
    {
        _engine = &engine;
        _t0 = engine.traffic();
        _start = Timer::elapsedSeconds();
        return gpap_counters_get(engine.handle(), &_c0);
    }
    // Reads and frees `p`: its counts, and its conflicting tuples of `k` literals each.
    gpap_status end(gpap_probe *p, int k)
    {
        const std::unique_ptr<gpap_probe, void (*)(gpap_probe *)> freed(p, gpap_probe_free);   // also if this throws
        gpap_probe_stats_get(p, &stats);
        tuples.assign((size_t) stats.conflicts * k, 0);
        gpap_status st = GPAP_OK;
        if (stats.conflicts > 0) st = gpap_probe_conflicts(p, tuples.data(), stats.conflicts);
        gpap_counters c1{};
        if (st == GPAP_OK) st = gpap_counters_get(_engine->handle(), &c1);
        seconds = Timer::elapsedSeconds() - _start;
        implications = (c1.props - c1.decs) - (_c0.props - _c0.decs);
        const MgiGpu::Traffic t1 = _engine->traffic();
        moved.uploads = t1.uploads - _t0.uploads;
        moved.bytesUp = t1.bytesUp - _t0.bytesUp;
        moved.downloads = t1.downloads - _t0.downloads;
        moved.bytesDown = t1.bytesDown - _t0.bytesDown;
        moved.copies = t1.copies - _t0.copies;
        moved.bytesCopied = t1.bytesCopied - _t0.bytesCopied;
        moved.launches = t1.launches - _t0.launches;
        moved.waitSeconds = t1.waitSeconds - _t0.waitSeconds;
        return st;
    }
    // What MGI moved during the call, for a log line.
    std::string traffic() const
    {
        char out[320];
        snprintf(out, sizeof out, "MGI moved %lld B up in %lld uploads, %lld B down in %lld downloads, "
                 "%lld B in %lld device copies; %lld launches, %.3f s waiting for them",
                 (long long) moved.bytesUp, (long long) moved.uploads, (long long) moved.bytesDown,
                 (long long) moved.downloads, (long long) moved.bytesCopied, (long long) moved.copies,
                 (long long) moved.launches, moved.waitSeconds);
        return out;
    }
    // Millions a second.
    static double rate(double count, double seconds) { return seconds > 0 ? count / seconds / 1e6 : 0; }

private:
    const GpapEngine *_engine = nullptr;
    gpap_counters _c0{};
    MgiGpu::Traffic _t0;
    float _start = 0;
};
