#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <vector>

#include "mgi/DeferredAPI.hpp"
#include "util/logger.hpp"
#include "util/sys/threading.hpp"
#include "util/sys/timer.hpp"

#ifdef MALLOB_USE_GPAP
#include <memory>

#include <gpap/gpap.h>
#include <gpap/gpu_api.hpp>

#include "app/sat/gpap/mgi_gpu.hpp"
#endif

// GPAP (github.com/yogevshalmon/gpap) in mallob's GPU clause interface (gpu_clause_interface.hpp):
// one GPAP engine per job, built over the job's formula on the GPU through MGI (MgiGpu). -gpap=1
// turns it on in a MALLOB_USE_GPAP build; otherwise it does nothing.
//
// This is the integration's base: the engine is built once and kept, and each round takes the
// clauses that sharing brought since the last one, but no algorithm uses them yet. A round only counts
// them, and pullResolveFromGPU returns nothing. An algorithm goes into round(), and what it returns
// goes out through pullResolveFromGPU.
//
// The interface's round thread makes every GPAP and MGI call, since neither is thread-safe;
// setFormula, takeShared and requestStop only hand over.
class InterfaceTestAlgoGPAP;
class AlgoGPAP
{
    friend InterfaceTestAlgoGPAP; // test_gpap_mgi.cpp: what waits for the next round

public:
    // What the rounds did. Read it when no round runs (the tests; the log at the job's end).
    struct Stats {
        double apiSeconds = 0;   // making MGI's API (an OpenCL context)
        double buildSeconds = 0; // opening the GPU through MGI and building the engine
        int32_t vars = 0;        // the formula's variables and clauses, as the engine holds them
        int64_t clauses = 0;
        int64_t deviceBytes = 0; // what MGI holds on the GPU for the engine
        bool built = false;      // the engine is up
        bool failed = false;     // making the API, opening the GPU or the build failed: no more tries
        int64_t rounds = 0, sharedClauses = 0, sharedLits = 0; // rounds with the engine up, and what they took
    };

    // mgiApi hands out MGI's API, asked for once the formula is there and a round needs the GPU.
    // memBytes is the GPU memory the engine may use (-gpap-mem).
    AlgoGPAP(std::function<mgi::DeferredAPI &()> mgiApi, bool enabled, size_t memBytes) :
        _mgi_api(std::move(mgiApi)), _enabled(enabled && built()), _mem_bytes(memBytes)
    {
        static std::atomic_bool warned{false};   // once per process, not once per job
        if (enabled && !built() && !warned.exchange(true))
            LOG(V1_WARN, "[GPAP] -gpap=1 needs a build with MALLOB_USE_GPAP=1: GPAP stays off\n");
    }
    // An API made elsewhere (tests).
    AlgoGPAP(mgi::DeferredAPI &mgiApi, bool enabled, size_t memBytes) :
        AlgoGPAP(std::function<mgi::DeferredAPI &()>([&mgiApi]() -> mgi::DeferredAPI & { return mgiApi; }),
                 enabled, memBytes) {}
    ~AlgoGPAP()
    {
        if (_stats.built)
            LOG(V2_INFO, "[GPAP] %lld rounds took %lld shared clauses (%lld literals)\n", (long long) _stats.rounds,
                (long long) _stats.sharedClauses, (long long) _stats.sharedLits);
#ifdef MALLOB_USE_GPAP
        gpap_engine_free(_e);
        gpap_formula_free(_f);
#endif
    }

    // Whether this build has GPAP.
    static constexpr bool built()
    {
#ifdef MALLOB_USE_GPAP
        return true;
#else
        return false;
#endif
    }
    bool enabled() const { return _enabled; }
    Stats stats() const { return _stats; }

    // The formula's clauses, zero-terminated. Only the first counts: the engine is built over it, and
    // a solver restart hands the same formula over again.
    void setFormula(std::vector<int> &&clauses)
    {
        auto lock = _mtx_formula.getLock();
        if (_has_formula) return;
        _formula = std::move(clauses);
        _has_formula = true;
    }
    // Clauses that sharing brought, zero-terminated: the next round takes them.
    void takeShared(const int *begin, size_t size)
    {
        if (!_enabled || _stop || _gave_up) return;
        auto lock = _mtx_shared.getLock();
        _shared.insert(_shared.end(), begin, begin + size);
    }
    // The job is over: a round that has not begun making the API or building the engine leaves it,
    // and later rounds do nothing (GpuClauseInterface::stopBackgroundThreads).
    void requestStop() { _stop = true; }

    // One round: the clauses that sharing brought since the last round. The first round after the
    // formula came opens the GPU and builds the engine; the clauses that came before it are dropped.
    inline void round()
    {
        std::vector<int> shared;
        {
            auto lock = _mtx_shared.getLock();
            shared.swap(_shared);
        }
        if (!_enabled || _stop || _stats.failed) return;
        if (!_stats.built && !buildEngine()) return;
        _stats.rounds++;
        for (int lit : shared) {
            if (lit == 0) _stats.sharedClauses++;
            else _stats.sharedLits++;
        }
    }

    // What the rounds found, zero-terminated: nothing yet.
    inline std::vector<int> pullResolveFromGPU() { return {}; }

private:
    std::function<mgi::DeferredAPI &()> _mgi_api;
    const bool _enabled;
    const size_t _mem_bytes;
    std::atomic_bool _stop{false};
    std::atomic_bool _gave_up{false}; // GPAP could not start: sharing's clauses are dropped at once
    Stats _stats;

    Mutex _mtx_formula;
    std::vector<int> _formula; // until the engine is built
    bool _has_formula = false;

    Mutex _mtx_shared;
    std::vector<int> _shared; // what sharing brought since the last round, zero-terminated

#ifdef MALLOB_USE_GPAP
    std::unique_ptr<MgiGpu> _gpu;
    gpap_formula *_f = nullptr;
    gpap_engine *_e = nullptr;
#endif

    // False until the engine is up: the formula has not come, the job stopped, or the build failed
    // (then _stats.failed, and the job goes on without GPAP).
    bool buildEngine()
    {
#ifdef MALLOB_USE_GPAP
        {
            auto lock = _mtx_formula.getLock();
            if (!_has_formula) return false;
        }
        // Anything thrown while GPAP starts ends GPAP for this job, not the process: MGI's kernel
        // loader lets OpenCL's exceptions through, and a large formula's copies may not fit in memory.
        const char *step = "making MGI's API";
        try {
            return startEngine(step);
        } catch (const std::exception &e) {
            return fail(step, e.what());
        } catch (...) {
            return fail(step, "an exception that is not a std::exception");
        }
#else
        return false;
#endif
    }

#ifdef MALLOB_USE_GPAP
    // buildEngine's steps; `step` names the one under way.
    bool startEngine(const char *&step)
    {
        const float t0 = Timer::elapsedSeconds();
        mgi::DeferredAPI &api = _mgi_api();
        const float t1 = Timer::elapsedSeconds();
        _stats.apiSeconds = t1 - t0;
        if (_stop) return false;
        step = "reading the formula";
        std::vector<int> formula;
        {
            auto lock = _mtx_formula.getLock();
            formula.swap(_formula); // the engine holds it from here
        }
        std::vector<int32_t> lits, lens;
        lits.reserve(formula.size());
        lens.reserve(std::count(formula.begin(), formula.end(), 0));
        int32_t vars = 0, len = 0;
        for (int lit : formula) {
            if (lit != 0) {
                lits.push_back(lit);
                vars = std::max(vars, std::abs(lit));
                len++;
            } else if (len > 0) { // an empty clause is left out: the solvers find it at once
                lens.push_back(len);
                len = 0;
            }
        }
        std::vector<int>().swap(formula);
        step = "opening the GPU through MGI";
        if (MgiGpu::open(api, _mem_bytes, &_gpu) != GPAP_OK) return fail(step, gpap_last_error());
        step = "building the engine";
        gpap_status st = gpap_formula_from_clauses(vars, lits.data(), lens.data(), (int32_t) lens.size(), &_f);
        if (st == GPAP_OK) st = gpap::engine_create_on(_f, nullptr, _gpu->share(), &_e);
        if (st != GPAP_OK) return fail(step, gpap_last_error());
        gpap_formula_free(_f); // the engine copied what it needs
        _f = nullptr;
        _stats.buildSeconds = Timer::elapsedSeconds() - t1;
        _stats.vars = vars;
        _stats.clauses = (int64_t) lens.size();
        _stats.deviceBytes = _gpu->deviceBytes();
        _stats.built = true;
        LOG(V2_INFO, "[GPAP] engine of %lld clauses over %d variables built in %.2f s (MGI's API %.2f s); %lld MiB on the GPU\n",
            (long long) _stats.clauses, _stats.vars, _stats.buildSeconds, _stats.apiSeconds,
            (long long) (_stats.deviceBytes >> 20));
        return true;
    }
#endif

    bool fail(const char *what, const char *why)
    {
        LOG(V1_WARN, "[GPAP] %s failed, so the job goes on without GPAP: %s\n", what, why);
#ifdef MALLOB_USE_GPAP
        gpap_engine_free(_e);
        gpap_formula_free(_f);
        _e = nullptr;
        _f = nullptr;
        _gpu.reset();
#endif
        _stats.failed = true;
        _gave_up = true;
        {
            auto lock = _mtx_shared.getLock();
            std::vector<int>().swap(_shared);
        }
        return false;
    }
};
