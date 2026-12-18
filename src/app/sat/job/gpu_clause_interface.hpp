
#pragma once

#include <atomic>
#include <chrono>
#include <future>
#include <limits>
#include <vector>

#include "app/sat/data/clause_metadata.hpp"
#include "app/sat/sharing/buffer/buffer_reader.hpp"
#include "app/sat/sharing/store/static_clause_store.hpp"
#include "mgi/DeferredAPI.hpp"
#include "mgi/MGIHelper.hpp"
#include "mgi_kernel/MGIShared.hpp"
#include "util/logger.hpp"
#include "util/sys/thread_pool.hpp"
#include "app/sat/data/environmental_clause_store.hpp"
#include "app/sat/parse/serialized_formula_parser.hpp"
#include "app/sat/job/algo_rebar.hpp"
#include "app/sat/job/algo_gpap.hpp"
#include "app/sat/job/gpu_api_source.hpp"
#include "app/sat/gpap/publisher.hpp"
#include "app/sat/gpap/round_input.hpp"

class InterfaceTestGpuClause;

// Manages data flow from and to the GPU, and makes the job's MGI API (GpuApiSource).
// Owned by ForkedSatJob, supplied to AnytimeSatClauseCommunicator by reference.
class GpuClauseInterface
{
    friend InterfaceTestGpuClause;

private:
    GpuApiSource _api_source;
#ifndef MALLOB_USE_GPAP
    // ReBaR takes the API when the job is created and compiles its kernel. A GPAP build has no
    // ReBaR, so it makes the API only when GPAP first needs the GPU.
    mgi::DeferredAPI &_mgi_api;
#endif
    StaticClauseStore<true> _post_buffer;
#ifndef MALLOB_USE_GPAP
    AlgoReBaR _rebar;
#endif
    AlgoGPAP _gpap;
    GpapRoundInput _round_input; // GPAP's input: the clauses sharing brought since the last round

    const int _pageSize{65536};

    bool _useBackgroundThreads = true;

public:
    // `makeApi` hands out MGI's API when the GPU is first needed; empty, the interface makes its own.
    GpuClauseInterface(GpuApiSource::Make makeApi, const Parameters &params, bool useBackgroundThreads = true) :
        _api_source(std::move(makeApi)),
#ifndef MALLOB_USE_GPAP
        _mgi_api(_api_source.get()),
#endif
        _post_buffer(params, false, 256, true, 1 << 20),
#ifndef MALLOB_USE_GPAP
        _rebar(_mgi_api, params.verifyGPUResolvents()),
#endif
        _gpap([this]() -> mgi::DeferredAPI & { return _api_source.get(); }, params.gpap(),
              size_t(params.gpapMem()) << 20, gpapOptions(params)),
        _round_input(size_t(params.gpapInputLits()))
    {
        this->_useBackgroundThreads = useBackgroundThreads;
        if (useBackgroundThreads)
            launchBackgroundThreads();
        LOG(V3_VERB, "Finished loading GPUClauseInterface\n");
    }
    // An API made elsewhere (tests).
    GpuClauseInterface(mgi::DeferredAPI &mgiApi, const Parameters &params, bool useBackgroundThreads = true) :
        GpuClauseInterface([&mgiApi]() -> mgi::DeferredAPI & { return mgiApi; }, params, useBackgroundThreads) {}
    ~GpuClauseInterface()
    {
        if (_useBackgroundThreads)
            joinBackgroundThreads();
    }

    // Asks the round threads to stop and returns at once: true once they are gone. The job polls it
    // before it is destroyed (ForkedSatJob::appl_isDestructible), so that its destructor never waits
    // on a GPU step in flight: building GPAP's engine takes seconds.
    bool stopBackgroundThreads()
    {
        _terminate = true;
        _gpap.requestStop();
        auto gone = [](std::future<void> &f) {
            return !f.valid() || f.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
        };
        return gone(_fut_pre) && gone(_fut_post);
    }

    // The job was suspended, or goes on: while it is suspended GPAP begins no round. One under way finishes,
    // the engine's build included. ReBaR's threads do not look at it.
    void setSuspended(bool suspended) { _suspended = suspended; }

    inline constexpr static bool canUseGPU()
    {
#ifdef MALLOB_USE_GPU
        return true;
#else
        return false;
#endif
    }

    // Whether the job hooks this interface into its clause sharing: always for ReBaR, with -gpap=1 for
    // GPAP. Unhooked, sharing runs as in a build without a GPU (the hook replaces cross-job sharing's).
    bool inUse() const
    {
#ifdef MALLOB_USE_GPAP
        return canUseGPU() && _gpap.enabled();
#else
        return canUseGPU();
#endif
    }

    // AlgoGPAP's options from mallob's.
    static GpapOptions gpapOptions(const Parameters &params)
    {
        GpapOptions o;
        o.work = params.gpapWork();
        o.probe.seconds = params.gpapProbeSeconds();
        return o;
    }
    // Called from MPI (sharing) side: the formula's serialized payload (compressed with -cf).
    // GPAP's engine holds the formula; ReBaR takes it with the shared clauses.
    void insertOriginalClauses(const int *begin, size_t size, bool compressed = false)
    {
#ifdef MALLOB_USE_GPAP
        if (_gpap.enabled())
            _gpap.setFormula(formulaClauses(begin, size, compressed));
#else
        const std::vector<int> clauses = formulaClauses(begin, size, compressed);
        insertClausesFromSharing(clauses.data(), clauses.size());
#endif
    }

    // The clauses of a formula's serialized payload, zero-terminated: an incremental job's payload
    // follows them with its assumptions, and -cf compresses it.
    static std::vector<int> formulaClauses(const int *begin, size_t size, bool compressed)
    {
        SerializedFormulaParser parser(Logger::getMainInstance(), begin, size);
        if (compressed)
            parser.setCompressed();
        std::vector<int> clauses;
        if (!compressed)
            clauses.reserve(size);
        int lit;
        while (parser.getNextLiteral(lit))
            clauses.push_back(lit);
        return clauses;
    }

    // Called from MPI (sharing) side; variant for sharing buffer. A sharing buffer holds its
    // clauses back to back, while the pre-buffer ends each one with a 0.
    void insertClausesFromSharing(BufferReader &reader)
    {
#ifdef MALLOB_USE_GPAP
        if (!_gpap.takesClauses())
            return;
#endif
        std::vector<int> clauses;
        size_t nbAdded = 0;

        while (true)
        {
            Mallob::Clause clause = reader.getNextIncomingClause();
            if (!clause.begin)
                break;
            clauses.insert(clauses.end(), clause.begin + ClauseMetadata::numInts(), clause.begin + clause.size);
            clauses.push_back(0);
            nbAdded++;
        }
        insertClausesFromSharing(clauses.data(), clauses.size());

        LOG(V2_INFO, "[GPU] received %lu clauses from sharing for the GPU\n", nbAdded);
    }
    // Called from MPI (sharing) side; variant for plain list of zero-terminated clauses
    void insertClausesFromSharing(const int *begin, size_t size)
    {
#ifdef MALLOB_USE_GPAP
        _round_input.add(std::vector<int>(begin, begin + size));
#else
        _pre_buffer.insert(begin, begin + size);
#endif
    }

    // Called from MPI (sharing) side
    std::vector<int> retrieveClauseBufferToShare(int limit)
    {
        int nbExportedClauses, nbExportedLits;
        auto result = _post_buffer.exportBuffer(limit, nbExportedClauses, nbExportedLits);
        _post_buffer_exports++;
        LOG(V2_INFO, "[GPU] post-buf yielded %lu clauses from GPU for sharing\n", nbExportedClauses);
        return result;
    }

private:
    // Our two background workers (ReBaR). A GPAP build runs only the first, GPAP's rounds.
    std::future<void> _fut_pre;  // prepares and submits GPU tasks
    std::future<void> _fut_post; // retrieves and processes GPU results
    std::atomic_bool _terminate{false};
    std::atomic_bool _suspended{false};
    std::atomic_long _post_buffer_exports{0}; // how many times sharing exported from the post-buffer
#ifdef MALLOB_USE_GPAP
    GpapPublisher _publisher{size_t(1) << 20}; // GPAP's clauses into the post-buffer, refused ones offered again after an export
#endif

#ifndef MALLOB_USE_GPAP
    // ReBaR's input: every shared clause, from which a round takes a page of related ones.
    EnvironmentalClauseStore _pre_buffer;
#endif

    void launchBackgroundThreads()
    {
        if (!canUseGPU())
            return;
#ifdef MALLOB_USE_GPAP
        if (!_gpap.enabled())
            return;
        _fut_pre = ProcessWideThreadPool::get().addTask([&]()
                                                        { runGpapRounds(); });
#else
        _fut_pre = ProcessWideThreadPool::get().addTask([&]()
                                                        { runPrepareGpuCalls(); });
        _fut_post = ProcessWideThreadPool::get().addTask([&]()
                                                         { runProcessGpuResults(); });
#endif
    }
    void joinBackgroundThreads()
    {
        stopBackgroundThreads();
        if (_fut_pre.valid())
            _fut_pre.get();
        if (_fut_post.valid())
            _fut_post.get();
    }

#ifdef MALLOB_USE_GPAP
    // GPAP's rounds, back to back on one thread: each takes what sharing brought since the last one and
    // runs its GPU work (which blocks for at most its budget), and what it found goes to the post-buffer at
    // once. With nothing new to take, or while the job is suspended, it looks again 10 ms later.
    void runGpapRounds()
    {
        while (!_terminate)
        {
            if (_suspended || !prepareGpuCall())
                usleep(10 * 1000);
        }
    }
#else
    void runPrepareGpuCalls()
    {
        while (!_terminate)
        {
            prepareGpuCall();

            // TODO find a better periodicity / trigger
            pause();
        }
    }
#endif
    // A second between rounds, cut short once the interface stops.
    void pause()
    {
        for (int i = 0; i < 100 && !_terminate; i++)
            usleep(10 * 1000);
    }
    // One round. GPAP: the clauses since the last round to the GPU, and what it found to the post-buffer;
    // false if no clause came.
    // ReBaR: a page of cohesive clauses from the pre-buffer to the GPU.
    bool prepareGpuCall()
    {
#ifdef MALLOB_USE_GPAP
        const std::vector<int> clauses = _round_input.take();
        _gpap.pushClausesToGpu(mgi::span<const int>(clauses));
        publish(_gpap.pullResolveFromGPU());
        return !clauses.empty();
#else
        const auto &clauses = _pre_buffer.getSelection(_pageSize);
        _rebar.pushClausesToGpu(mgi::span<const int>(clauses));
        return true;
#endif
    }
#ifdef MALLOB_USE_GPAP
    // Hands GPAP's clauses to the post-buffer, after any it refused before (GpapPublisher).
    void publish(std::vector<int> &&found)
    {
        _publisher.publish(std::move(found), _post_buffer_exports.load(), [this](int *lits, int len)
                           { return _post_buffer.addClause({lits, len, len}); });
    }
#else
    void runProcessGpuResults()
    {
        while (!_terminate)
        {
            // Occasionally retrieve clauses from the GPU
            // and insert them into the postbuffer.
            auto clauses = fetchClausesFromGpu();
            int clausePos = 0;
            for (int i = 0; i < clauses.size(); i++)
            {
                if (clauses[i] == 0)
                {
                    _post_buffer.addClause({clauses.data() + clausePos, i - clausePos, i - clausePos});
                    clausePos = i + 1;
                }
            }

            // TODO find a better periodicity / trigger
            pause();
        }
    }
#endif

    inline mgi::Memory getFromCacheOr();

    // Should be called in the same thread as push
    // Not thread safe!
    std::vector<int> fetchClausesFromGpu()
    {
        #ifdef MALLOB_USE_GPAP
        return _gpap.pullResolveFromGPU();
        #else
        return _rebar.pullResolveFromGPU();
        #endif
    }
};
