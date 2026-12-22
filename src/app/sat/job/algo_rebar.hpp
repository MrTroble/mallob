#pragma once

#include "mgi/DeferredAPI.hpp"

struct InterfaceTestGpuClause;

class AlgoReBaR
{
    friend InterfaceTestGpuClause;

    mgi::DeferredAPI &_mgi_api;
    mgi::Kernel resolutionKernel;
    mgi::Task lastTask;
    std::vector<mgi::Task> tasksToRetire;
    size_t lastClauseAmount = 0;
    mgi::Memory currentReservoir;
    mgi::Memory mgiInfo;
    mgi::Memory outputResolveIndices;
    mgi::Memory outputResolve;
    std::vector<std::vector<mgi::Memory>> pagesLoaded;
    bool _verify_gpu_resolvents = false;

public:
    AlgoReBaR(mgi::DeferredAPI &mgiApi, bool verify_gpu_resolvents) : _mgi_api(mgiApi),
                                                                      _verify_gpu_resolvents(verify_gpu_resolvents)
    {
        #ifdef MALLOB_USE_GPU
        using namespace mgi;
        // WAIT_FOR_DEBUGGER
        resolutionKernel = mgiApi.loadKernel("mgi_kernel/resolution_kernel.cpp");
        mgiInfo = mgiApi.allocate(from(AllocationInfo::from(MemoryType::Global, sizeof(MGIInfo)))).back();
        #endif
    }

    inline std::tuple<size_t, size_t, std::vector<uint32_t>> prepareClauseFormat(mgi::span<int> values)
    {
        #ifdef MALLOB_USE_GPU
        std::vector<uint32_t> prefixes;
        prefixes.push_back((uint32_t)pagesLoaded.size()); // ADD CURRENT PAGE ID AT THE START
        prefixes.push_back(0);

        uint32_t maxSize = 0;
        for (auto i = std::find(values.begin(), values.end(), 0);
             i != values.end(); i = std::find(i + 1, values.end(), 0))
        {
            const auto last = prefixes.back();
            const auto current = std::distance(values.begin(), i);
            prefixes.push_back(current + 1);
            maxSize = std::max(maxSize, (uint32_t)(current - last));
            std::sort(values.begin() + last, values.begin() + current, [](auto valueL, auto valueR)
                      { return abs(valueL) < abs(valueR); });
        }
        maxSize *= maxSize; // Could be quadratic

        auto clauseAmount = prefixes.size() - 1;

        // Past the end
        const auto last = prefixes.back();
        if (last < values.size())
        {
            std::sort(values.begin() + last, values.end(), [](auto valueL, auto valueR)
                      { return abs(valueL) < abs(valueR); });
            prefixes.push_back(std::distance(values.begin(), values.end()) + 1);
        }
        else
        {
            clauseAmount--; // We have a trailing zero;
        }
        assert(clauseAmount != SIZE_MAX);
        return {clauseAmount, maxSize, std::move(prefixes)};
        #else
        return {0, 0, {}};
        #endif
    }

    // TODO getLoad() function or sth similar?
    // Function called from within (?)
    inline void pushClausesToGpu(mgi::span<const int> values)
    {
        #ifdef MALLOB_USE_GPU
        LOG(V3_VERB, "Start push to GPU\n");
        using namespace mgi;

        // TODO Prefix calculations multi threaded!!!
        // TODO Do not extra copy! Sort somewhere else
        std::vector<int> copy(values.begin(), values.end());
        const auto [clauseAmount, maxSize, prefixes] = prepareClauseFormat({copy});
        if (clauseAmount == 0)
        {
            LOG(V1_WARN, "No resolvents submitted to gpu!\n");
            return;
        }

        // We need n^2 / 2 to compare each to each
        const auto sizeOfY = (size_t)floor((float)(clauseAmount) / 2.0f);
        const auto sizeOfResolventInfos = clauseAmount * sizeof(MGIReservoir);
        std::array allocations = {
            AllocationInfo::from<int>(MemoryType::Constant, copy),         // TODO remove copy
            AllocationInfo::from<uint32_t>(MemoryType::Constant, prefixes) // CTAD is bad in 17 ... :(
        };
        auto memories = _mgi_api.allocate(allocations);
        pagesLoaded.push_back(memories);
        if (lastClauseAmount < clauseAmount)
        { // Reallocate after size changes
            const std::array realloc = {AllocationInfo::from(MemoryType::DeviceLocal, sizeOfResolventInfos),
                                        AllocationInfo::from(MemoryType::DeviceLocal, (clauseAmount + 2) * sizeof(m_uint))};
            const auto reservoirMemory = _mgi_api.allocate(realloc);
            if (currentReservoir)
            {
                _mgi_api.copyMemoryWait(currentReservoir, reservoirMemory[0], from(MemoryCopyInfo{lastClauseAmount * sizeof(MGIReservoir)}));
                _mgi_api.freeObj(currentReservoir);
            }
            if (outputResolveIndices)
                _mgi_api.freeObj(outputResolveIndices);
            currentReservoir = reservoirMemory[0];
            outputResolveIndices = reservoirMemory[1];
            lastClauseAmount = clauseAmount;
        }
        _mgi_api.writeMemory(mgiInfo, from(BufferUpdateInfo::from(from(maxSize))));
        std::vector<mgi::Memory> descriptors = {mgiInfo, memories[0], memories[1], memories[0], memories[1], currentReservoir};
        // TODO Reuse allocation

        TaskInfo taskInfo{{}, TaskType::Long, {clauseAmount, sizeOfY, 1}};
        taskInfo.kernel = this->resolutionKernel;
        taskInfo.function = "findResolventsReservoir";
        taskInfo.descriptor.memory = descriptors;
        taskInfo.groupSizes[0] = std::min(clauseAmount, (size_t)4);
        taskInfo.groupSizes[1] = std::min(sizeOfY, (size_t)4);
        if (lastTask)
        {
            taskInfo.waitForTasks.push_back(lastTask);
            tasksToRetire.push_back(lastTask);
        }
        lastTask = _mgi_api.queueTasks(from(taskInfo)).back();
        #endif
    }

    inline void verifyGPUResolvents(const std::vector<int> &result)
    {
        #ifdef MALLOB_USE_GPU
        using namespace mgi;
        LOG(V1_WARN, "Verifying GPU resolvents, this might be slow!\n");
        ReadInfo readSize{lastClauseAmount * sizeof(MGIReservoir)};
        ReadLock lock = _mgi_api.readMemory(currentReservoir, from(readSize));
        auto reservoirsCurrent = ((MGIReservoir *)lock.ptr[0]);

        auto startPtr = result.begin();
        uint32_t reservoirID = 0;
        uint32_t clauseCount = 0;
        for (auto &reservoir : mgi::span<MGIReservoir>(reservoirsCurrent, lastClauseAmount))
        {
            reservoirID++;
            if (reservoir.resolve.literal == 0)
                continue;
            const auto endPtr = std::find(startPtr, result.end(), 0);
            std::vector<int> resolvedClause(startPtr, endPtr);
            auto clauseSize = std::distance(startPtr, endPtr);
            if (clauseSize <= 0)
            {
                LOG(V0_CRIT, "Produced empty clause %lu!\n", reservoirID);
                assert(false);
            }
            clauseCount++;
            if (reservoir.resolve.resolvedSize != clauseSize)
            {
                LOG(V0_CRIT, "Produced %lu clause of size %lu but reservoir %lu expected %u!\n", clauseCount, clauseSize, reservoirID, reservoir.resolve.resolvedSize);
                assert(false);
            }
            const auto &page = pagesLoaded[reservoir.resolve.page1];
            std::array<std::vector<int>, 2> clauses;
            std::array<std::tuple<uint32_t, uint32_t>, 2> indexRanges = {{{0, 0}, {0, 0}}};
            for (auto clauseID : {reservoir.resolve.clauseOne, reservoir.resolve.clauseTwo})
            {
                ReadInfo readSize{2 * sizeof(uint32_t), (clauseID + 1) * sizeof(uint32_t)};
                ReadLock lock = _mgi_api.readMemory(page[1], from(readSize));
                const auto clauseOnePtr = (uint32_t *)lock.ptr[0];
                indexRanges[clauseID == reservoir.resolve.clauseOne ? 0 : 1] = {clauseOnePtr[0], clauseOnePtr[1]};
            }
            for (uint32_t i = 0; i < 2; i++)
            {
                const auto &[startIdx, endIdx] = indexRanges[i];
                const auto size = endIdx - startIdx;
                ReadInfo readSize{size * sizeof(int), startIdx * sizeof(int)};
                ReadLock lock = _mgi_api.readMemory(page[0], from(readSize));
                clauses[i].assign((int *)lock.ptr[0], (int *)lock.ptr[0] + size - 1);
            }
            bool foundAny = false;
            for (uint32_t i = 0; i < 2; i++)
            {
                bool found = std::find(clauses[i].begin(), clauses[i].end(), reservoir.resolve.literal) != clauses[i].end();
                if (found)
                {
                    size_t otherIdx = (i + 1) % 2;
                    bool found2 = std::find(clauses[otherIdx].begin(), clauses[otherIdx].end(), -reservoir.resolve.literal) != clauses[otherIdx].end();
                    foundAny = true;
                    if (found2)
                        break;
                }
            }
            if (!foundAny)
            {
                LOG(V0_CRIT, "Produced resolvent %lu with resolved literal %d but no parent clause contained it!\n", reservoirID, reservoir.resolve.literal);
                assert(false);
            }
            for (const auto &lit : resolvedClause)
            {
                bool found = std::find(clauses[0].begin(), clauses[0].end(), lit) != clauses[0].end() || std::find(clauses[1].begin(), clauses[1].end(), lit) != clauses[1].end();
                if (!found)
                {
                    LOG(V0_CRIT, "Produced resolvent %lu with literal %d but no parent clause contained it!\n", reservoirID, lit);
                    assert(false);
                }
            }
            for (size_t i = 0; i < 2; i++)
            {
                for (const auto &lit : clauses[i])
                {
                    if (lit == reservoir.resolve.literal || lit == -reservoir.resolve.literal)
                        continue;
                    bool found = std::find(resolvedClause.begin(), resolvedClause.end(), lit) != resolvedClause.end();
                    if (!found)
                    {
                        LOG(V0_CRIT, "Produced resolvent %lu missing literal %d from parent clause %lu!\n", reservoirID, lit, i);
                        assert(false);
                    }
                }
            }
            startPtr = endPtr + 1;
        }
        #endif
    }

    inline std::vector<int> pullResolveFromGPU()
    {
        #ifdef MALLOB_USE_GPU
        using namespace mgi;
        if (!lastTask)
        {
            LOG(V1_WARN, "No resolvent task was started, therefore could not pull from GPU!\n");
            return {};
        }
        _mgi_api.waitTasks(from(lastTask));
        for (const auto t : tasksToRetire)
            _mgi_api.freeObj(t);
        _mgi_api.freeObj(lastTask);
        tasksToRetire.clear();
        lastTask = {};
        // Compute outputs
        TaskInfo taskInfo{{}, TaskType::Burst, {lastClauseAmount, 1, 1}};
        taskInfo.kernel = this->resolutionKernel;
        taskInfo.function = "clauseOuts";
        taskInfo.descriptor.memory = {mgiInfo, currentReservoir, outputResolveIndices};
        taskInfo.groupSizes[0] = std::min(lastClauseAmount, (size_t)16);
        _mgi_api.queueWaitTasks(from(taskInfo));

        ReadInfo readSize{sizeof(uint32_t), (lastClauseAmount + 1) * sizeof(uint32_t)};
        uint32_t sizeRead = 0;
        {
            ReadLock lock = _mgi_api.readMemory(outputResolveIndices, from(readSize));
            sizeRead = *((uint32_t *)lock.ptr[0]);
        }
        if (sizeRead == 0)
        {
            LOG(V3_VERB, "No resolvents found!\n");
            return {};
        }
        const auto output = mgi::AllocationInfo::from(MemoryType::Global, sizeRead * sizeof(int));
        if (outputResolve)
            _mgi_api.freeObj(outputResolve); // TODO Reuse if smaller
        outputResolve = _mgi_api.allocate(from(output)).back();

        // TODO use all pages
        std::vector<TaskInfo> tasks(pagesLoaded.size());
        size_t pageIdx = 0;
        for (const auto &page : pagesLoaded)
        {
            TaskInfo resolveTask{{}, TaskType::Burst, {lastClauseAmount, 1, 1}};
            resolveTask.kernel = this->resolutionKernel;
            resolveTask.function = "resolve";
            resolveTask.descriptor.memory = {mgiInfo, currentReservoir, page[0], page[1], page[0], page[1], outputResolveIndices, outputResolve};
            resolveTask.groupSizes[0] = std::min(lastClauseAmount, (size_t)16);
            tasks[pageIdx++] = resolveTask;
        }
        _mgi_api.queueWaitTasks(tasks);
        printDebugOutput(_mgi_api, resolutionKernel, mgiInfo);

        ReadInfo readInfo{output.size};
        std::vector<int> result;
        {
            ReadLock lock = _mgi_api.readMemory(outputResolve, from(readInfo));
            const auto start = (int *)lock.ptr[0];
            result.assign(start, start + sizeRead);
        }

        if (_verify_gpu_resolvents)
        {
            verifyGPUResolvents(result);
        }

        for (const auto &page : pagesLoaded)
        {
            for (const auto m : page)
                _mgi_api.freeObj(m);
        }
        pagesLoaded.clear();
        return result;
        #else
        return {};
        #endif
    }
};
