
#pragma once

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

class InterfaceTestGpuClause;

// Manages data flow from and to the GPU.
// Owned by ForkedSatJob (same life scope as the DeferredAPI object),
// supplied to AnytimeSatClauseCommunicator by reference.
class GpuClauseInterface
{
    friend InterfaceTestGpuClause;

private:
    mgi::DeferredAPI &_mgi_api;
    StaticClauseStore<true> _post_buffer;
    AlgoReBaR _rebar;
    AlgoGPAP _gpap;

    const int _pageSize{65536};

    bool _useBackgroundThreads = true;

public:
    GpuClauseInterface(mgi::DeferredAPI &mgiApi, const Parameters &params, bool useBackgroundThreads = true) : _mgi_api(mgiApi),
                                                                                                               _post_buffer(params, false, 256, true, 1 << 20),
                                                                                                               _rebar(mgiApi, params.verifyGPUResolvents()),
                                                                                                               _gpap(mgiApi)
    {
        this->_useBackgroundThreads = useBackgroundThreads;
        if (useBackgroundThreads)
            launchBackgroundThreads();
        LOG(V3_VERB, "Finished loading GPUClauseInterface\n");
    }
    ~GpuClauseInterface()
    {
        if (_useBackgroundThreads)
            joinBackgroundThreads();
    }

    inline constexpr static bool canUseGPU()
    {
#ifdef MALLOB_USE_GPU
        return true;
#else
        return false;
#endif
    }

    // Called from MPI (sharing) side: the formula's serialized payload (compressed with -cf)
    void insertOriginalClauses(const int *begin, size_t size, bool compressed = false)
    {
        const std::vector<int> clauses = formulaClauses(begin, size, compressed);
        insertClausesFromSharing(clauses.data(), clauses.size());
    }

    // The clauses of a formula's serialized payload, zero-terminated: an incremental job's payload
    // follows them with its assumptions, and -cf compresses it.
    static std::vector<int> formulaClauses(const int *begin, size_t size, bool compressed)
    {
        SerializedFormulaParser parser(Logger::getMainInstance(), begin, size);
        if (compressed)
            parser.setCompressed();
        std::vector<int> clauses;
        int lit;
        while (parser.getNextLiteral(lit))
            clauses.push_back(lit);
        return clauses;
    }

    // Called from MPI (sharing) side; variant for sharing buffer. A sharing buffer holds its
    // clauses back to back, while the pre-buffer ends each one with a 0.
    void insertClausesFromSharing(BufferReader &reader)
    {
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

        LOG(V2_INFO, "[GPU] pre-buf received %lu clauses from sharing for GPU\n", nbAdded);
    }
    // Called from MPI (sharing) side; variant for plain list of zero-terminated clauses
    void insertClausesFromSharing(const int *begin, size_t size)
    {
        _pre_buffer.insert(begin, begin + size);
    }

    // Called from MPI (sharing) side
    std::vector<int> retrieveClauseBufferToShare(int limit)
    {
        int nbExportedClauses, nbExportedLits;
        auto result = _post_buffer.exportBuffer(limit, nbExportedClauses, nbExportedLits);
        LOG(V2_INFO, "[GPU] post-buf yielded %lu clauses from GPU for sharing\n", nbExportedClauses);
        return result;
    }

private:
    // Our two background workers:
    std::future<void> _fut_pre;  // prepares and submits GPU tasks
    std::future<void> _fut_post; // retrieves and processes GPU results
    bool _terminate{false};

    EnvironmentalClauseStore _pre_buffer;

    void launchBackgroundThreads()
    {
        if (!canUseGPU())
            return;
        _fut_pre = ProcessWideThreadPool::get().addTask([&]()
                                                        { runPrepareGpuCalls(); });
        _fut_post = ProcessWideThreadPool::get().addTask([&]()
                                                         { runProcessGpuResults(); });
    }
    void joinBackgroundThreads()
    {
        _terminate = true;
        if (_fut_pre.valid())
            _fut_pre.get();
        if (_fut_post.valid())
            _fut_post.get();
    }

    void runPrepareGpuCalls()
    {
        while (!_terminate)
        {
            // Occasionally prepare a page of cohesive clauses
            // from the prebuffer and forward it to the GPU.
            const auto &clauses = _pre_buffer.getSelection(_pageSize);
            #ifdef MALLOB_USE_GPAP
            _gpap.pushClausesToGpu(mgi::span<const int>(clauses));
            #else
            _rebar.pushClausesToGpu(mgi::span<const int>(clauses));
            #endif
            
            // TODO find a better periodicity / trigger
            usleep(1000 * 1000); // 1s
        }
    }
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
            usleep(1000 * 1000); // 1s
        }
    }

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
