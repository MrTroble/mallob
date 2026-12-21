#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <vector>

#include "app/sat/data/clause_metadata.hpp"
#include "app/sat/gpap/found.hpp"
#include "app/sat/gpap/gpap_options.hpp"
#include "mgi/DeferredAPI.hpp"
#include "util/logger.hpp"
#include "util/sys/threading.hpp"
#include "util/sys/timer.hpp"

#ifdef MALLOB_USE_GPAP
#include <gpap/gpap.h>

#include "app/sat/gpap/engine.hpp"
#include "app/sat/gpap/strategy.hpp"
#include "app/sat/gpap/work.hpp"
#endif

// GPAP (github.com/yogevshalmon/gpap) in mallob's GPU clause interface (gpu_clause_interface.hpp):
// one GPAP engine per job (GpapEngine, gpap/engine.hpp), built over the job's formula on the GPU through
// MGI. -gpap=1 turns it on in a MALLOB_USE_GPAP build; otherwise it does nothing.
//
// The first round builds the engine; it is kept. Every round gets the clauses sharing brought since the last
// one, feeds the units among them to the engine, and runs the strategies of its work (gpap/work.hpp), each in
// its own file over the engine: for now failed-literal probing (gpap/probe.hpp). What they find goes out once
// each, through pullResolveFromGPU, into sharing.
//
// The interface's round thread makes every GPAP and MGI call, since neither is thread-safe;
// setFormula and requestStop only hand over.
class InterfaceTestAlgoGPAP;
class AlgoGPAP
{
    friend InterfaceTestAlgoGPAP; // test_gpap_mgi.cpp: the formula it holds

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
        int64_t rounds = 0, sharedClauses = 0, sharedLits = 0; // rounds that took clauses, and what they took
        int64_t unitsFolded = 0;   // the shared units the root gained
#ifdef MALLOB_USE_GPAP
        GpapWork::Stats work;      // what the strategies did
#endif
    };

    // mgiApi hands out MGI's API, asked for once the formula is there and a round needs the GPU.
    // memBytes is the GPU memory the engine may use (-gpap-mem); options say what the rounds run.
    AlgoGPAP(std::function<mgi::DeferredAPI &()> mgiApi, bool enabled, size_t memBytes,
             const GpapOptions &options = {}) :
        _mgi_api(std::move(mgiApi)), _enabled(enabled && built()), _mem_bytes(memBytes)
#ifdef MALLOB_USE_GPAP
        , _work(options)
#endif
    {
        (void) options;
        static std::atomic_bool warned{false};   // once per process, not once per job
        if (enabled && !built() && !warned.exchange(true))
            LOG(V1_WARN, "[GPAP] -gpap=1 needs a build with MALLOB_USE_GPAP=1: GPAP stays off\n");
#ifdef MALLOB_USE_GPAP
        if (_enabled && !_work.error().empty()) fail("reading -gpap-work", _work.error().c_str());
#endif
    }
    // An API made elsewhere (tests).
    AlgoGPAP(mgi::DeferredAPI &mgiApi, bool enabled, size_t memBytes, const GpapOptions &options = {}) :
        AlgoGPAP(std::function<mgi::DeferredAPI &()>([&mgiApi]() -> mgi::DeferredAPI & { return mgiApi; }),
                 enabled, memBytes, options) {}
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
    Stats stats() const
    {
        Stats s = _stats;
#ifdef MALLOB_USE_GPAP
        s.work = _work.stats();
#endif
        return s;
    }
#ifdef MALLOB_USE_GPAP
    // What MGI moved for the engine so far, also once a failure closed it, and the rows its last call used (0
    // without an engine).
    MgiGpu::Traffic traffic() const { return _engine.traffic(); }
    int32_t rows() const { return _engine.rows(); }
    // Whether the plug waits for the GPU by polling and sleeping, not spinning in the driver.
    bool gpuPolls() const { return _engine.polls(); }
#endif

    // The formula's clauses, zero-terminated. Only the first counts: the engine is built over it, and
    // a solver restart hands the same formula over again. Once GPAP gave up, none is kept. It gives up here when
    // clauses carry IDs, for a proof or on-the-fly checking: the ones it finds would have none.
    void setFormula(std::vector<int> &&clauses)
    {
        auto lock = _mtx_formula.getLock();
        if (_has_formula || _gave_up) return;
        if (_enabled && ClauseMetadata::enabled()) {
            LOG(V1_WARN, "[GPAP] off for this job: its clauses carry IDs (proofs, on-the-fly checking), GPAP's would not\n");
            _gave_up = true;
            return;
        }
        _formula = std::move(clauses);
        _has_formula = true;
    }
    // Whether shared clauses are still wanted: GPAP is on, and has neither stopped nor given up.
    bool takesClauses() const { return _enabled && !_stop && !_gave_up; }
    // The job is over: a round that has not begun making the API or building the engine leaves it,
    // and later rounds do nothing (GpuClauseInterface::stopBackgroundThreads).
    void requestStop() { _stop = true; }

    // One round, with the clauses shared since the last one, zero-terminated. The first round after the
    // formula came opens the GPU and builds the engine.
    inline void pushClausesToGpu(mgi::span<const int> clauses)
    {
        if (!_enabled || _stop || _stats.failed) return;
        if (!_stats.built && !buildEngine()) return;
        if (!clauses.empty()) _stats.rounds++;
        for (int lit : clauses) {
            if (lit == 0) _stats.sharedClauses++;
            else _stats.sharedLits++;
        }
#ifdef MALLOB_USE_GPAP
        runRound(clauses);
#endif
    }

    // What the rounds found since the last call: zero-terminated clauses, each literal ascending, each entailed by
    // the formula, each handed out once. The round thread calls it, right after pushClausesToGpu.
    inline std::vector<int> pullResolveFromGPU() { return _found.take(); }

private:
    std::function<mgi::DeferredAPI &()> _mgi_api;
    const bool _enabled;
    const size_t _mem_bytes;
    std::atomic_bool _stop{false};
    std::atomic_bool _gave_up{false}; // GPAP failed or cannot serve the job: sharing's clauses are not kept
    Stats _stats;

    Mutex _mtx_formula;
    std::vector<int> _formula; // until the engine is built
    bool _has_formula = false;

    GpapFound _found;          // what the strategies found and pullResolveFromGPU has not taken yet
#ifdef MALLOB_USE_GPAP
    GpapEngine _engine;
    GpapWork _work;            // the strategies the rounds run, in order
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
        bool stopped = false;
        const bool up = attempt("making MGI's API", [&](const char *&step) { return startEngine(step, stopped); });
        return up && !stopped;
#else
        return false;
#endif
    }

#ifdef MALLOB_USE_GPAP
    // buildEngine's steps; `step` names the one under way. *stopped if the job stopped while MGI's API was made.
    gpap_status startEngine(const char *&step, bool &stopped)
    {
        const float t0 = Timer::elapsedSeconds();
        mgi::DeferredAPI &api = _mgi_api();
        const float t1 = Timer::elapsedSeconds();
        _stats.apiSeconds = t1 - t0;
        if ((stopped = _stop)) return GPAP_OK;
        std::vector<int> formula;
        {
            auto lock = _mtx_formula.getLock();
            formula.swap(_formula); // the engine holds it from here
        }
        const gpap_status st = _engine.build(api, _mem_bytes, std::move(formula), step);
        if (st != GPAP_OK) return st;
        _stats.buildSeconds = Timer::elapsedSeconds() - t1;
        _stats.vars = _engine.vars();
        _stats.clauses = _engine.clauses();
        _stats.deviceBytes = _engine.deviceBytes();
        _stats.built = true;
        LOG(V2_INFO, "[GPAP] engine of %lld clauses over %d variables built in %.2f s (MGI's API %.2f s); %lld MiB on the GPU\n",
            (long long) _stats.clauses, _stats.vars, _stats.buildSeconds, _stats.apiSeconds,
            (long long) (_stats.deviceBytes >> 20));
        LOG(V2_INFO, "[GPAP] the rounds run %s\n", _work.describe().c_str());
        return GPAP_OK;
    }

    // A round's GPU work: the shared units go into the engine, then each strategy of the work runs if it is due.
    // A step that fails ends GPAP for the job, and the round with it.
    void runRound(mgi::span<const int> clauses)
    {
        if (!clauses.empty() && !attempt("reading the shared units", [&](const char *&step) {
                int64_t folded = 0;
                const gpap_status st = _engine.feed(clauses, &folded, step);
                _stats.unitsFolded += folded;
                return st;
            }))
            return;
        GpapRound round{_engine, clauses, _found};
        for (const std::unique_ptr<GpapStrategy> &s : _work.strategies()) {
            if (_stop || !_engine.open() || _engine.unsat()) return;
            if (!attempt(s->task(), [&](const char *&step) { return s->due(round) ? s->run(round, step) : GPAP_OK; }))
                return;
        }
    }

    // Runs `f`, one step of GPAP's work. A GPAP call that fails, or anything thrown, ends GPAP for this job, not
    // the process (fail). `step` names the step under way; `f` may narrow it. False if GPAP failed.
    template <class F> bool attempt(const char *step, F &&f)
    {
        try {
            const gpap_status st = f(step);
            return st == GPAP_OK || fail(step, gpap_last_error());
        } catch (const std::exception &e) {
            return fail(step, e.what());
        } catch (...) {
            return fail(step, "an exception that is not a std::exception");
        }
    }
#endif

    bool fail(const char *what, const char *why)
    {
        LOG(V1_WARN, "[GPAP] %s failed, so the job goes on without GPAP: %s\n", what, why);
#ifdef MALLOB_USE_GPAP
        _engine.close();
#endif
        _stats.failed = true;
        _gave_up = true;
        auto lock = _mtx_formula.getLock();
        std::vector<int>().swap(_formula);   // the job goes on without GPAP: no copy of its formula
        return false;
    }
};
