#include <atomic>
#include <chrono>
#include <cstring>
#include <thread>
#undef MALLOB_USE_GPAP
#include "mpi.h"
#include "util/random.hpp"
#include "util/logger.hpp"
#include "util/sys/timer.hpp"
#include "comm/mympi.hpp"
#include "util/params.hpp"
#include "util/sys/process.hpp"
#include "mgi/KernelLoader.hpp"
#include "mgi/DeferredAPI.hpp"
#include "mgi/MGIHelper.hpp"
#include "app/sat/job/gpu_clause_interface.hpp"

using namespace mgi;

class InterfaceTestGpuClause
{
public:
    GpuClauseInterface interface;

    void testGpuPush(mgi::span<const int> value)
    {
        if (!interface._rebar._verify_gpu_resolvents)
        {
            LOG(V2_INFO, "Force on gpu resolvent verification!\n");
            interface._rebar._verify_gpu_resolvents = true;
        }
        interface._rebar.pushClausesToGpu(value);
    }

    void preTests()
    {
        const auto v = interface._rebar.pullResolveFromGPU();
        assert(v.empty());
        interface._rebar.pushClausesToGpu(mgi::span<const int>{});
        const auto v2 = interface._rebar.pullResolveFromGPU();
        assert(v2.empty());
    }

    std::vector<int> testWaitForTasks()
    {
        auto status = interface._mgi_api.getStatus(from(interface._rebar.lastTask)).back();
        LOG(V2_INFO, "Status: %d!\n", status);
        while (status != TaskStatus::Complete)
        {
            status = interface._mgi_api.getStatus(from(interface._rebar.lastTask)).back();
            LOG(V2_INFO, "Status: %d!\n", status);
            sleep(1);
        }
        if (interface._rebar.lastTask)
            interface._mgi_api.waitTasks(from(interface._rebar.lastTask));
        if (!interface._rebar.tasksToRetire.empty())
            interface._mgi_api.waitTasks(interface._rebar.tasksToRetire);
        return interface._rebar.pullResolveFromGPU();
    }

    inline void print()
    {
        printDebugOutput(interface._mgi_api, interface._rebar.resolutionKernel, interface._rebar.mgiInfo);
    }

    std::vector<MGIReservoir> testAfterPush(size_t count)
    {
        std::vector<MGIReservoir> copyRes(count);
        const auto readLock = interface._mgi_api.readMemory(interface._rebar.currentReservoir, from(ReadInfo{sizeof(MGIReservoir) * count}));
        std::copy((MGIReservoir *)readLock.ptr[0], (MGIReservoir *)readLock.ptr[0] + count, copyRes.begin());
        return copyRes;
    }
};

inline std::pair<std::vector<int>, std::vector<uint32_t>> mgi_generate(const std::vector<std::vector<int>> &values, uint32_t &sizeX)
{
    std::vector<int> assig;
    std::vector<uint32_t> starts;
    starts.push_back(0); // PAGE ID at the start
    for (auto &vecs : values)
    {
        const auto current = assig.size();
        starts.push_back(current);
        assig.resize(current + vecs.size() + 1);
        std::copy(vecs.begin(), vecs.end(), assig.begin() + current);
        assig[current + vecs.size()] = 0;
    }
    starts.push_back(assig.size());
    sizeX = values.size();
    return {assig, starts};
}

#ifdef MGI_API_OCL_HOST
static void CL_CALLBACK markDestroyed(cl_mem, void *destroyed)
{
    static_cast<std::atomic<bool> *>(destroyed)->store(true);
}

inline bool waitFor(const std::atomic<bool> &flag)
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!flag && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return flag;
}

inline cl_uint referenceCount(Task task)
{
    cl_uint count = 0;
    MGI_DB_CHECK(clGetEventInfo((cl_event)task.internal, CL_EVENT_REFERENCE_COUNT, sizeof(count), &count, nullptr),
                 "Could not read the event's reference count!");
    return count;
}

void testFreeObj(DeferredAPI &deferred, Task sampleTask)
{
    LOG(V2_INFO, "Start freeObj Testing!\n");
    const std::array allocs = {AllocationInfo{{}, MemoryType::DeviceLocal, 128}};
    const auto memory = deferred.allocate(allocs).at(0);
    assert(memory);
    std::atomic<bool> destroyed{false};
    MGI_DB_CHECK(clSetMemObjectDestructorCallback((cl_mem)memory.internal, &markDestroyed, &destroyed),
                 "Could not set the destructor callback!");
    deferred.freeObj(memory);
    const bool wasDestroyed = waitFor(destroyed);
    assert(wasDestroyed);
    LOG(V2_INFO, "Memory destroyed by freeObj\n");

    const auto event = (cl_event)sampleTask.internal;
    MGI_DB_CHECK(clRetainEvent(event), "Could not retain the event!");
    const auto before = referenceCount(sampleTask);
    deferred.freeObj(sampleTask);
    const auto after = referenceCount(sampleTask);
    LOG(V2_INFO, "Task reference count before freeObj: %u, after: %u\n", before, after);
    assert(after + 1 == before);
    MGI_DB_CHECK(clReleaseEvent(event), "Could not release the event!");
    LOG(V2_INFO, "freeObj finished!\n");
}

// Stub strategy: one slab per memory type, every allocation of that type becomes a sub-buffer
// whose origin is rounded up to the alignment the backend requires.
struct PackedAllocationStrategy : public AllocationStrategy
{
    // regions() and slabs() are const, so the observed values are recorded in mutable members.
    mutable size_t lastAlignment = 0;
    mutable std::vector<AllocationRegions> lastRegions;

    struct Layout
    {
        std::vector<AllocationSlab> slabs;
        std::vector<AllocationRegions> regions;
    };

    static Layout layout(span<const AllocationInfo> infos, span<const MemoryRequirements> requirements)
    {
        assert(infos.size() == requirements.size());
        Layout result;
        for (size_t i = 0; i < infos.size(); i++)
        {
            size_t slabIndex = 0;
            while (slabIndex < result.slabs.size() && result.slabs[slabIndex].type != infos[i].type)
                slabIndex++;
            if (slabIndex == result.slabs.size())
                result.slabs.push_back(AllocationSlab{0, infos[i].type});
            auto &slab = result.slabs[slabIndex];
            const size_t alignment = std::max<size_t>(1, requirements[i].alignment);
            const size_t offset = (slab.size + alignment - 1) / alignment * alignment;
            result.regions.push_back(AllocationRegions{offset, requirements[i].size, slabIndex});
            slab.size = offset + requirements[i].size;
        }
        return result;
    }

    std::vector<AllocationSlab> slabs(span<const AllocationInfo> infos, span<const MemoryRequirements> requirements) const override
    {
        return layout(infos, requirements).slabs;
    }

    bool needsSubBuffers(span<const AllocationInfo>) const override { return true; }

    std::vector<AllocationRegions> regions(span<const AllocationInfo> infos, span<const MemoryRequirements> requirements) const override
    {
        lastAlignment = requirements.empty() ? 0 : requirements[0].alignment;
        lastRegions = layout(infos, requirements).regions;
        return lastRegions;
    }
};
#endif

void testAllocationStrategy(DeferredAPI &deferred)
{
    LOG(V2_INFO, "Start AllocationStrategy Testing!\n");
    const char first[] = "FirstSubBuffer";                      // Odd sizes force padding between the sub-buffers
    const char second[] = "SecondSubBufferWithMoreData";
    const char local[] = "DeviceLocalSubBuffer";
    const std::vector<AllocationInfo> infos = {
        {{}, MemoryType::Global, sizeof(first), first, sizeof(first)},
        {{}, MemoryType::Global, sizeof(second), second, sizeof(second)},
        {{}, MemoryType::DeviceLocal, sizeof(local), local, sizeof(local)},
        {{}, MemoryType::Global, 33},
    };

    PackedAllocationStrategy strategy;
    const auto memories = deferred.allocate(infos, strategy);
    assert(memories.size() == infos.size());
    for (size_t i = 0; i < memories.size(); i++)
    {
        assert(memories[i]);
        for (size_t j = 0; j < i; j++)
            assert(memories[i].internal != memories[j].internal);
    }

    // The backend handed the strategy an alignment and the regions respect it.
    const auto &regions = strategy.lastRegions;
    assert(strategy.lastAlignment >= 1);
    assert(regions.size() == infos.size());
    for (const auto &region : regions)
        assert(region.offset % strategy.lastAlignment == 0);
    // The three Global allocations share one slab and do not overlap, the DeviceLocal one has its own.
    assert(regions[0].index == regions[1].index && regions[1].index == regions[3].index);
    assert(regions[2].index != regions[0].index);
    assert(regions[1].offset >= regions[0].offset + infos[0].size);
    assert(regions[3].offset >= regions[1].offset + infos[1].size);
    LOG(V2_INFO, "Sub-buffer alignment: %zu, offsets: %zu, %zu, %zu\n", strategy.lastAlignment,
        regions[0].offset, regions[1].offset, regions[3].offset);

    const auto expectContent = [&](Memory memory, const void *expected, size_t size)
    {
        const std::array reads = {ReadInfo{size}};
        const auto readData = deferred.readMemory(memory, reads);
        assert(std::memcmp(readData.ptr[0], expected, size) == 0);
    };
    expectContent(memories[0], first, sizeof(first));
    expectContent(memories[1], second, sizeof(second));
    expectContent(memories[2], local, sizeof(local));

    // Writing a sub-buffer must not touch its neighbours in the same slab.
    std::vector<uint8_t> pattern(infos[3].size, 0xAB);
    const std::array updates = {BufferUpdateInfo{pattern.data(), pattern.size(), 0}};
    deferred.writeMemory(memories[3], updates);
    expectContent(memories[3], pattern.data(), pattern.size());
    expectContent(memories[0], first, sizeof(first));
    expectContent(memories[1], second, sizeof(second));

    for (const auto memory : memories)
        deferred.freeObj(memory);
    LOG(V2_INFO, "AllocationStrategy finished!\n");
}

void testReadWholeMemory(DeferredAPI &deferred)
{
    LOG(V2_INFO, "Start whole memory read Testing!\n");
    const char data[] = "WholeMemoryReadTestData-0123456789";
    constexpr size_t dataSize = sizeof(data);
    const std::vector<AllocationInfo> infos = {
        {{}, MemoryType::Global, dataSize, data, dataSize},
        {{}, MemoryType::DeviceLocal, dataSize, data, dataSize},
        {{}, MemoryType::Constant, dataSize, data, dataSize},
    };
    const auto memories = deferred.allocate(infos);
    assert(memories.size() == infos.size());

    const std::array whole = {ReadInfo{SIZE_MAX}};
    for (const auto memory : memories)
    {
        const auto readData = deferred.readMemory(memory, whole);
        assert(readData.ptr.size() == 1);
        assert(readData.ptr[0] != nullptr);
        assert(std::memcmp(readData.ptr[0], data, dataSize) == 0);
    }
    LOG(V2_INFO, "Whole read finished!\n");

    constexpr size_t offset = 5;
    const std::array fromOffset = {ReadInfo{SIZE_MAX, offset}};
    for (const auto memory : memories)
    {
        const auto readData = deferred.readMemory(memory, fromOffset);
        assert(readData.ptr.size() == 1);
        assert(std::memcmp(readData.ptr[0], data + offset, dataSize - offset) == 0);
    }
    LOG(V2_INFO, "Whole read from an offset finished!\n");

    const std::array mixed = {ReadInfo{SIZE_MAX}, ReadInfo{4, 3}};
    for (const auto memory : memories)
    {
        const auto readData = deferred.readMemory(memory, mixed);
        assert(readData.ptr.size() == 2);
        assert(std::memcmp(readData.ptr[0], data, dataSize) == 0);
        assert(std::memcmp(readData.ptr[1], data + 3, 4) == 0);
    }
    LOG(V2_INFO, "Mixed read finished!\n");

    const char other[] = "NeighbourInTheSameSlab";
    const std::vector<AllocationInfo> packedInfos = {
        {{}, MemoryType::Global, dataSize, data, dataSize},
        {{}, MemoryType::Global, sizeof(other), other, sizeof(other)},
    };
    PackedAllocationStrategy strategy;
    const auto packed = deferred.allocate(packedInfos, strategy);
    assert(packed.size() == packedInfos.size());
    {
        const auto readData = deferred.readMemory(packed[0], whole);
        assert(std::memcmp(readData.ptr[0], data, dataSize) == 0);
    }
    {
        const auto readData = deferred.readMemory(packed[1], whole);
        assert(std::memcmp(readData.ptr[0], other, sizeof(other)) == 0);
    }

    for (const auto memory : memories)
        deferred.freeObj(memory);
    for (const auto memory : packed)
        deferred.freeObj(memory);
    LOG(V2_INFO, "Whole memory read finished!\n");
}

void testRoutine()
{
    DeferredAPI deferred = initMGI();
    Kernel kernel = deferred.loadKernel("mgi_kernel/test_kernel.cpp");
    assert(kernel);

    const char testData[] = "HelloThisIsTestData!";
    constexpr size_t sizeOfTestData = sizeof(testData);

    LOG(V2_INFO, "Starting Allocation Tests!\n");
    AllocationInfo globalAllocation = {{}, MemoryType::Global, 128};
    AllocationInfo globalWithInitalMemory = {{}, MemoryType::Global, sizeOfTestData, testData, sizeOfTestData};
    AllocationInfo deviceLocal = {{}, MemoryType::DeviceLocal, 128};
    AllocationInfo deviceLocalWithInitalMemory = {{}, MemoryType::DeviceLocal, sizeOfTestData, testData, sizeOfTestData};
    AllocationInfo constWithInitalMemory = {{}, MemoryType::Constant, sizeOfTestData, testData, sizeOfTestData};
    std::vector<AllocationInfo> infos{globalAllocation, globalWithInitalMemory, deviceLocal, deviceLocalWithInitalMemory, constWithInitalMemory};
    const auto memories = deferred.allocate(infos);
    for (const auto memory : memories)
    {
        assert(memory);
    }
    LOG(V2_INFO, "Allocations finished!\n");
    LOG(V2_INFO, "Start Read Testing!\n");
    std::vector<ReadInfo> readInfos = {ReadInfo{sizeOfTestData}};
    {
        const auto readData = deferred.readMemory(memories[1], readInfos);
        LOG(V2_INFO, "Read Global: %s\n", (const char *)readData.ptr[0]);
        assert(strcmp((const char *)readData.ptr[0], testData) == 0);
    }
    {
        const auto readData = deferred.readMemory(memories[3], readInfos);
        LOG(V2_INFO, "Read Device Local: %s\n", (const char *)readData.ptr[0]);
        assert(strcmp((const char *)readData.ptr[0], testData) == 0);
    }
    {
        const auto readData = deferred.readMemory(memories[4], readInfos);
        LOG(V2_INFO, "Read Constant Local: %s\n", (const char *)readData.ptr[0]);
        assert(strcmp((const char *)readData.ptr[0], testData) == 0);
    }
    LOG(V2_INFO, "Read finished!\n");
    {
        const std::array copyInfos = {MemoryCopyInfo{sizeOfTestData}};
        deferred.copyMemoryWait(memories[1], memories[0], copyInfos);

        const auto copiedData = deferred.readMemory(memories[0], readInfos);
        assert(std::memcmp(copiedData.ptr[0], testData, sizeOfTestData) == 0);
    }
    LOG(V2_INFO, "Memory Copy finished!\n");

    LOG(V2_INFO, "Start Task Testing!\n");
    std::vector<uint32_t> values(64);
    std::iota(values.begin(), values.end(), 0u);
    std::vector taskTestAllocs = {AllocationInfo::from<uint32_t>(MemoryType::DeviceLocal, values)};
    const auto taskMems = deferred.allocate(taskTestAllocs);
    TaskInfo taskInfo{{}, TaskType::Long, {64, 1, 1}, kernel, "test", taskMems};
    std::array taskInfos = {taskInfo};
    const auto status = deferred.queueWaitTasks(taskInfos);
    {
        std::array readsIn = {ReadInfo{values.size() * sizeof(uint32_t)}};
        const auto readData = deferred.readMemory(taskMems[0], readsIn);
        for (size_t i = 0; i < values.size(); i++)
        {
            const auto shaderValue = ((uint32_t *)readData.ptr[0])[i];
            assert(shaderValue == i * 2);
        }
    }
    const auto tasksOut = deferred.queueTasks(taskInfos);
    const auto preWait = deferred.getStatus(tasksOut);
    assert(preWait.size() == 1);
    assert(preWait[0] != TaskStatus::Error);
    deferred.waitTasks(tasksOut);
    const auto postWait = deferred.getStatus(tasksOut);
    assert(postWait.size() == 1);
    assert(postWait[0] == TaskStatus::Complete);
    LOG(V2_INFO, "Kernel Tasks finished!\n");
    LOG(V2_INFO, "Memory Write Test Start!\n");
    std::vector<uint32_t> valuesLeft(values.size() / 2, 1u);
    std::vector<uint32_t> valuesRight(values.size() / 2, 2u);
    std::vector updateInfos = {BufferUpdateInfo::from<uint32_t>(valuesLeft),
                               BufferUpdateInfo::from<uint32_t>(valuesRight, valuesLeft.size() * sizeof(uint32_t))};
    deferred.writeMemory(taskMems[0], updateInfos);
    {
        std::array readsIn = {ReadInfo{values.size() * sizeof(uint32_t)}};
        const auto readData = deferred.readMemory(taskMems[0], readsIn);
        const uint32_t *ptr = (uint32_t *)readData.ptr[0];
        for (size_t i = 0; i < valuesLeft.size(); i++)
        {
            assert(ptr[i] == 1);
        }
        for (size_t i = 0; i < valuesRight.size(); i++)
        {
            assert(ptr[i + valuesLeft.size()] == 2);
        }
    }
    LOG(V2_INFO, "Memory Write finished!\n");

#ifdef MGI_API_OCL_HOST
    testFreeObj(deferred, tasksOut[0]);
#endif

    testAllocationStrategy(deferred);
    testReadWholeMemory(deferred);

    LOG(V2_INFO, "GPU Clause Interface test\n");

    {
        InterfaceTestGpuClause gpuInterface{GpuClauseInterface{deferred, Parameters(), false}};
        gpuInterface.preTests();

        // Test clauses: All positiv + All negativ
        const size_t elementsPerClaus = 16;
        std::vector<int> clauses(2 * elementsPerClaus + 1);
        clauses[elementsPerClaus] = 0;
        for (size_t i = 0; i < elementsPerClaus; i++)
        {
            clauses[i] = i + 1;
            clauses[i + elementsPerClaus + 1] = -(int)i - 1;
        }
        assert(GpuClauseInterface::canUseGPU());
        gpuInterface.testGpuPush(clauses);
        gpuInterface.testWaitForTasks();

        LOG(V2_INFO, "Finished GPU Tasks\n");

        gpuInterface.print();

        const auto reservoirsLast = gpuInterface.testAfterPush(2);
        assert(reservoirsLast[0].resolve.literal == 0);
        // Tautology should not be added to reservoir
    }
    {
        InterfaceTestGpuClause gpuInterface{GpuClauseInterface{deferred, Parameters(), false}};

        uint32_t sizeX = 0;
        auto [literals, ends] = mgi_generate({{1, -2, 3}, {1, 5, 6}, {1, 2, 6}}, sizeX); // 1 and 3 are resolvable
        gpuInterface.testGpuPush(literals);
        const auto toTest = gpuInterface.testWaitForTasks();

        std::string toTestStr = "Resolved: ";
        for (auto x : toTest)
            toTestStr += std::to_string(x) + ",";
        toTestStr += "\nFrom: ";
        for (auto x : literals)
            toTestStr += std::to_string(x) + ",";
        LOG(V2_INFO, "%s\n", toTestStr.c_str());

        assert(toTest[0] == 1);
        assert(toTest[1] == 3);
        assert(toTest[2] == 6);

        LOG(V2_INFO, "Finished GPU Tasks\n");

        gpuInterface.print();

        const auto reservoirsLast = gpuInterface.testAfterPush(3);
        assert(reservoirsLast[2].resolve.clauseOne == 2);
        assert(reservoirsLast[2].resolve.clauseTwo == 0);
        assert(reservoirsLast[2].resolve.literal == 2);
        assert(reservoirsLast[2].resolve.resolvedSize == 3);
    }
    LOG(V2_INFO, "Finished Clause Interface test\n");
}

namespace test
{
#include "mgi_kernel/resolution_kernel.cpp"
    inline std::pair<std::vector<int>, std::vector<uint32_t>> generate(const std::vector<std::vector<int>> &values)
    {
        return mgi_generate(values, MGI_GSIZE_X);
    }

    void testResolutionKernel()
    {
        LOG(V2_INFO, "Begin Kernel TESTS on HOST!\n");

        // Test clauses: All positiv + All negativ
        const size_t elementsPerClaus = 16;
        std::vector<int> clauses(2 * elementsPerClaus + 1);
        clauses[elementsPerClaus] = 0;
        for (size_t i = 0; i < elementsPerClaus; i++)
        {
            clauses[i] = i + 1;
            clauses[i + elementsPerClaus + 1] = -(int)i - 1;
        }

        std::vector<uint32_t> beginings{0, elementsPerClaus + 1, 2 * elementsPerClaus + 2};
        beginings.push_back(0); // Page ID
        std::vector<MGIResolveInfo> resolves(2);
        findResolvents(clauses.data(), beginings.data(), resolves.data());
        MGIResolveInfo localResolve = resolves[0];
        assert(localResolve.clauseTwo == 1);
        assert(localResolve.clauseOne == 0);
        assert(localResolve.literal != 0);
        assert(std::abs(localResolve.literal) <= elementsPerClaus);

        MGI_GSIZE_X = 2;
        MGI_GSIZE_Y = 1;
        MGI_GID_X = 0;

        MGIInfo mgiInfo;
        mgiInfo.maxClauseSize = 20000;

        /*
         * Self note it  is ySize = floor(n/2)
         */

        {
            MGIReservoir reservoir;
            findResolventsReservoir(&mgiInfo, clauses.data(), beginings.data(), clauses.data(), beginings.data(), &reservoir);
            assert(reservoir.resolve.literal == 0);
            // Tautology should not be added to reservoir
        }

        {
            auto [literals, ends] = generate({{1, -2, 3}, {1, 5, 6}}); // Not resolvable
            MGIReservoir reservoir{{0}, 0};
            findResolventsReservoir(&mgiInfo, literals.data(), ends.data(), literals.data(), ends.data(), &reservoir);
            assert(reservoir.resolve.literal == 0);
            resolves.clear();
            resolves.resize(2);
            findResolvents(literals.data(), ends.data(), resolves.data());
            MGIResolveInfo localResolve = resolves[0];
            assert(localResolve.literal == 0);
        }
        {
            MGI_GSIZE_X = 3;
            MGI_GSIZE_Y = 1;
            auto [literals, ends] = generate({{1, -2, 3}, {1, 5, 6}, {1, 2, 6}}); // 1 and 3 are resolvable
            std::array<MGIReservoir, 3> reservoir;
            for (size_t i = 0; i < reservoir.size(); i++)
            {
                MGI_GID_X = i;
                findResolventsReservoir(&mgiInfo, literals.data(), ends.data(), literals.data(), ends.data(), reservoir.data());
            }
            assert(reservoir[2].resolve.literal == 2);
            assert(reservoir[2].resolve.resolvedSize == 3);
            assert(reservoir[2].resolve.clauseOne == 2);
            assert(reservoir[2].resolve.clauseTwo == 0);

            assert(reservoir[0].resolve.literal == 0);
            assert(reservoir[1].resolve.literal == 0);

            std::vector<m_uint> outs{0, 0, 0};
            std::vector<int> values{};
            values.resize(3);
            resolve(&mgiInfo, reservoir.data(), literals.data(), ends.data(), literals.data(), ends.data(), outs.data(), values.data());
            assert(values[0] == 1);
            assert(values[1] == 3);
            assert(values[2] == 6);
        }
        {
            auto [literals, ends] = generate({{1, -2, 3}, {1, 2, 6}}); // 1 and 3 are resolvable
            MGI_GSIZE_X = 2;
            MGI_GSIZE_Y = 1;
            MGI_GID_X = 0;
            std::array<MGIReservoir, 2> reservoir;
            findResolventsReservoir(&mgiInfo, literals.data(), ends.data(), literals.data(), ends.data(), reservoir.data());
            MGI_GID_X = 1;
            findResolventsReservoir(&mgiInfo, literals.data(), ends.data(), literals.data(), ends.data(), reservoir.data());
            assert(reservoir[0].resolve.literal == 2);
            assert(reservoir[0].resolve.resolvedSize == 3);
            assert(reservoir[0].resolve.clauseOne == 0);
            assert(reservoir[0].resolve.clauseTwo == 1);

            assert(reservoir[1].resolve.literal == 2);
            assert(reservoir[1].resolve.resolvedSize == 3);
            assert(reservoir[1].resolve.clauseOne == 1);
            assert(reservoir[1].resolve.clauseTwo == 0);
        }
        LOG(V2_INFO, "End Kernel TESTS on HOST!\n");
    }
}

int main(int argc, char *argv[])
{

    MyMpi::init();
    Timer::init();
    int rank = 0; // MyMpi::rank(MPI_COMM_WORLD);

    Process::init(rank);

    Random::init(rand(), rand());
    Logger::init(rank, V5_DEBG);

    Parameters params;
    params.init(argc, argv);
    MyMpi::setOptions(params);

    test::testResolutionKernel();
    testRoutine();

    MPI_Finalize();
}