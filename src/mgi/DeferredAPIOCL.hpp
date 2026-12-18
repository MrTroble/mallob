#pragma once

#include "DeferredAPICommon.hpp"

#define CL_HPP_TARGET_OPENCL_VERSION 300
#include <CL/opencl.hpp>

namespace mgi
{
    
    struct OCLSetup
    {
        cl::Context context;
        cl::Platform platform;
        std::vector<cl::Device> devicesUsed;
        std::vector<std::vector<cl::CommandQueue>> queues;
    };

    inline cl_mem_flags toOCLMemoryType(MemoryType type)
    {
        switch (type)
        {
        case MemoryType::Constant:
            return CL_MEM_READ_ONLY | CL_MEM_HOST_NO_ACCESS;
        case MemoryType::DeviceLocal:
            return CL_MEM_READ_WRITE | CL_MEM_HOST_NO_ACCESS;
        case MemoryType::Uniform:
            return CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR;
        case MemoryType::Global:
            return CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR;
        default:
            LOG(V0_CRIT, "The given type is not valid for buffer creation! Extension defined?\n");
            return {};
        }
    }

    // Sub-buffers inherit ALLOC_HOST_PTR/USE_HOST_PTR/COPY_HOST_PTR from their parent; passing them is invalid.
    inline cl_mem_flags toOCLSubBufferFlags(MemoryType type)
    {
        return toOCLMemoryType(type) & ~(cl_mem_flags)(CL_MEM_ALLOC_HOST_PTR | CL_MEM_USE_HOST_PTR | CL_MEM_COPY_HOST_PTR);
    }

    // Required origin alignment (in bytes) of sub-buffers on a device.
    // CL_DEVICE_MEM_BASE_ADDR_ALIGN is reported in bits.
    inline size_t subBufferAlignment(const cl::Device &device)
    {
        cl_uint bits = 0;
        if (clGetDeviceInfo(device(), CL_DEVICE_MEM_BASE_ADDR_ALIGN, sizeof(bits), &bits, nullptr) != CL_SUCCESS)
            return 1;
        return std::max<size_t>(1, bits / 8);
    }

    inline TaskStatus toTaskStatus(cl_int value)
    {
        switch (value)
        {
        case CL_QUEUED:
            return TaskStatus::Queued;
        case CL_SUBMITTED:
            return TaskStatus::Submitted;
        case CL_RUNNING:
            return TaskStatus::Running;
        case CL_COMPLETE:
            return TaskStatus::Complete;
        default:
            return TaskStatus::Error;
        }
    }

    struct ClearReadDataGlobal
    {
        cl_command_queue queue;
        cl_mem memory;
    };

    struct ClearReadDataCopy
    {
        cl_mem stagingBuffer;
    };


    struct KernelPack {
        std::unique_lock<std::shared_mutex> lock;
        cl_kernel kernel;
    };


    // Shared between the map and every thread that is currently using the memory.
    struct MemoryState
    {
        std::shared_mutex mutex;
        bool freed = false; // guarded by mutex
    };

    struct MemoryEntry
    {
        MemoryType type = MemoryType::Global;
        size_t memSize = 0;
        std::shared_ptr<MemoryState> state;
    };

    class OCLDeferredAPI
    {
        OCLSetup init;
        std::vector<size_t> alignmentsPerDevice; // sub-buffer origin alignment in bytes, indexed like init.devicesUsed
        KernelLoader loader;
        std::vector<cl::Program> programs;
        ProtectedMap<std::unordered_map<Memory, MemoryEntry>> memoryInfo;
        ProtectedMap<std::unordered_map<std::string, std::vector<std::pair<Kernel, cl_kernel>>>> kernelCache;

        friend class KernelLoader;

        size_t selectDevice()
        {
            // TODO make this device selection MPI dependent
            int rank = MyMpi::rank(MPI_COMM_WORLD);
            return (size_t)rank % init.queues.size();
        }

        cl_command_queue selectQueue(size_t deviceID)
        {
            return init.queues[deviceID].back().get();
        }

        cl_command_queue selectQueue()
        {
            return selectQueue(selectDevice());
        }

        static void clearGlobalReadLock(std::vector<void *> &ptr, void *queuePtr)
        {
            if (queuePtr == nullptr)
                return;
            if (ptr.empty())
                return;
            const auto &data = *((ClearReadDataGlobal *)queuePtr);

            std::vector<cl_event> events(ptr.size());
            mgi::OnExit raiiEventsHandle([&]()
                                         { for(auto event : events) clReleaseEvent(event); });
            size_t index = 0;
            for (const auto mapped : ptr)
            {
                MGI_DB_CHECK(clEnqueueUnmapMemObject(data.queue, data.memory, mapped, 0, nullptr, events.data() + index++),
                             "Could not unmap mem object!");
            }
            MGI_DB_CHECK(clWaitForEvents(events.size(), events.data()), "Event wait failed!");
            free(queuePtr);
        }

        static void clearCopyReadLock(std::vector<void *> &ptr, void *queuePtr)
        {
            if (queuePtr == nullptr || ptr.empty())
                return;
            const auto &data = *((ClearReadDataCopy *)queuePtr);
            clReleaseMemObject(data.stagingBuffer);
            free(queuePtr);
        }

        KernelPack selectKernel(const std::string &name, Kernel program)
        {
            KernelPack pack{std::unique_lock<std::shared_mutex>(kernelCache.mutex)};
            {
                const auto iter = kernelCache.map.find(name);
                if (iter != std::end(kernelCache.map))
                {
                    const auto &simpleMap = iter->second;
                    for (auto [p, kernel] : simpleMap)
                    {
                        if (p == program) {
                            pack.kernel = kernel;
                            return pack;
                        }
                    }
                }
            }
            auto &simpelMap = kernelCache.map[name];
            const auto compiled = programs[program.internal].get();
            cl_int error;
            const auto func = clCreateKernel(compiled, name.c_str(), &error);
            MGI_ERROR_CHECK(error, "Could not create kernel with name '%s' and id %u", return {}, name.c_str(), program.internal);
            simpelMap.emplace_back(program, func);
            pack.kernel = func;
            return pack;
        }

    public:
        OCLDeferredAPI(OCLSetup &&init) : init(std::move(init))
        {
            alignmentsPerDevice.reserve(this->init.devicesUsed.size());
            for (const auto &device : this->init.devicesUsed)
                alignmentsPerDevice.push_back(subBufferAlignment(device));
        }

        // The largest buffer every device of the context can hold (CL_DEVICE_MAX_MEM_ALLOC_SIZE), so that a
        // caller can stay under it: allocate() does not return a failed allocation. 0 if a device cannot tell.
        size_t maxAllocationSize() const
        {
            size_t least = 0;
            for (const auto &device : init.devicesUsed)
            {
                cl_ulong bytes = 0;
                if (clGetDeviceInfo(device(), CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(bytes), &bytes, nullptr) != CL_SUCCESS || bytes == 0)
                    return 0;
                least = least == 0 ? (size_t)bytes : std::min(least, (size_t)bytes);
            }
            return least;
        }

        // Whether this runs on NVIDIA's OpenCL, whose wait for a task spins, taking a CPU core.
        bool onNvidia() const
        {
            return init.platform.getInfo<CL_PLATFORM_NAME>().find("NVIDIA") != std::string::npos;
        }

        Kernel loadKernel(const std::string &file, const KernelCache &cache = {})
        {
            // TODO Caching
            return loader.loadKernel(this, file);
        }

        std::vector<Memory> allocate(span<const AllocationInfo> infos, const AllocationStrategy &strategy = {})
        {
            const size_t deviceID = selectDevice();
            const size_t alignment = alignmentsPerDevice[deviceID];
            // Sub-buffer origins must be aligned; the size itself needs no padding.
            std::vector<MemoryRequirements> requirements(infos.size());
            std::transform(infos.begin(), infos.end(), requirements.begin(), [alignment](const AllocationInfo &info)
                           { return MemoryRequirements{info.size, alignment}; });
            const auto slabsToAllocate = strategy.slabs(infos, requirements);
            std::vector<cl_mem> subBuffers;
            {
                std::vector<cl_mem> slabs;
                bool success = false;
                // On failure everything created so far is released. Sub-buffers keep their parent alive.
                mgi::OnExit allocationCleanup([&]()
                                              {
                    if (success) return;
                    for (auto slab : slabs) clReleaseMemObject(slab);
                    for (auto buffer : subBuffers) if (buffer) clReleaseMemObject(buffer);
                    subBuffers.clear(); });
                slabs.reserve(slabsToAllocate.size());
                for (auto &slab : slabsToAllocate)
                {
                    cl_mem_flags flags = toOCLMemoryType(slab.type);
                    cl_int error = 0;
                    cl_mem memory = clCreateBuffer(init.context.get(), flags, slab.size, nullptr, &error);
                    MGI_ERROR_CHECK(error, "Slab creation failed for buffer with type %u", return {}, (uint32_t)slab.type);
                    slabs.push_back(memory);
                }
                if (strategy.needsSubBuffers(infos))
                {
                    const auto regions = strategy.regions(infos, requirements);
                    subBuffers.resize(infos.size());
                    for (size_t i = 0; i < infos.size(); i++)
                    {
                        const auto &info = infos[i];
                        const auto &region = regions[i];
                        if (region.index >= slabs.size() ||
                            region.offset % alignment != 0 ||
                            region.size != info.size ||
                            region.offset + region.size > slabsToAllocate[region.index].size ||
                            slabsToAllocate[region.index].type != info.type)
                        {
                            LOG(V0_CRIT, "Invalid sub-buffer region %zu: offset %zu (alignment %zu), size %zu (requested %zu), slab %zu\n",
                                i, region.offset, alignment, region.size, info.size, region.index);
                            assert(false);
                            return {};
                        }
                        cl_mem_flags flags = toOCLSubBufferFlags(info.type);
                        cl_buffer_region buff_region{region.offset, region.size};
                        cl_int error = 0;
                        cl_mem subbuffer = clCreateSubBuffer(slabs[region.index], flags, CL_BUFFER_CREATE_TYPE_REGION, &buff_region, &error);
                        MGI_ERROR_CHECK(error, "Subbuffer creation failed with type %u", return {}, (uint32_t)info.type)
                        subBuffers[i] = subbuffer;
                    }
                    // The sub-buffers hold a reference to their slab, the slab handles are no longer needed.
                    for (auto slab : slabs)
                        clReleaseMemObject(slab);
                }
                else
                {
                    subBuffers = std::move(slabs);
                }
                success = true;
            }

            cl_command_queue queue = selectQueue(deviceID);
            std::vector<cl_event> events;
            mgi::OnExit raiiEventsHandle([&]()
                                         { for(auto event : events) clReleaseEvent(event); });
            events.reserve(infos.size());
            std::vector<cl_mem> buffersToRetain;
            buffersToRetain.reserve(infos.size());
            OnExit stagingBuffersRetain([&]()
                                        { for(const auto stager : buffersToRetain) clReleaseMemObject(stager); });
            std::vector<std::pair<Memory, MemoryEntry>> entriesToInsert;
            entriesToInsert.reserve(infos.size());
            for (size_t i = 0; i < infos.size(); i++)
            {
                const auto &info = infos[i];
                const auto buffer = subBuffers[i];
                entriesToInsert.emplace_back(Memory{(size_t)buffer}, MemoryEntry{info.type, info.size, std::make_shared<MemoryState>()});
                if (info.initialMemory == nullptr || info.initialSize == 0)
                    continue;
                assert(info.initialSize <= info.size);
                if (isHostAccessable(info.type))
                { // TODO: This can be segregated earlier for more performance
                    cl_event event{};
                    MGI_DB_CHECK(clEnqueueWriteBuffer(queue, buffer, false, 0, info.initialSize, info.initialMemory, 0, nullptr, &event),
                                 "Could not enqueue write on allocate!");
                    events.push_back(event);
                }
                else
                {
                    // TODO Enable staging caches
                    cl_int error{};
                    const auto stagingBuffer = clCreateBuffer(init.context.get(), toOCLMemoryType(MemoryType::Global), info.initialSize, nullptr, &error);
                    MGI_DB_CHECK(error, "Failed to create staging buffer!");
                    buffersToRetain.push_back(stagingBuffer);

                    cl_event writeToStagingEvent{};
                    MGI_DB_CHECK(clEnqueueWriteBuffer(queue, stagingBuffer, false, 0, info.initialSize, info.initialMemory, 0, nullptr, &writeToStagingEvent),
                                 "Could not enqueue write on allocate!");

                    cl_event event{};
                    MGI_DB_CHECK(clEnqueueCopyBuffer(queue, stagingBuffer, buffer, 0, 0, info.initialSize, 1, &writeToStagingEvent, &event),
                                 "Copy buffer in allocation failed!");
                    events.push_back(event);
                }
            }
            if(!events.empty()) {
                MGI_DB_CHECK(clWaitForEvents(events.size(), events.data()), "Write/Map Events failed!");
                for (auto event : events)
                    clReleaseEvent(event);
                events.clear();
            }

            // Type and mutex are published together, so a lookup never sees one without the other.
            this->memoryInfo.insert(entriesToInsert.begin(), entriesToInsert.end());

            std::vector<Memory> memories(subBuffers.size());
            std::transform(subBuffers.begin(), subBuffers.end(), memories.begin(), [](cl_mem mem)
                           { return Memory{(size_t)mem}; });
            return memories;
        }

        ReadLock readMemory(Memory memory, span<const ReadInfo> reads)
        {
            assert(!reads.empty());
            MemoryEntry entry;
            if (!memoryInfo.tryGet(memory, entry))
            {
                LOG(V0_CRIT, "readMemory on an unknown or already freed memory!\n");
                assert(false);
                return {};
            }
            // The aliasing constructor shares ownership of the whole state, so the mutex outlives the ReadLock.
            ReadLock readLock(std::shared_ptr<std::shared_mutex>(entry.state, &entry.state->mutex));
            if (entry.state->freed)
            { // freeObj won the race between our lookup and acquiring the lock
                LOG(V0_CRIT, "readMemory on a memory that was freed concurrently!\n");
                assert(false);
                return {};
            }
            readLock.ptr.reserve(reads.size());
            cl_int error{};
            const auto queue = selectQueue();
            std::vector<cl_event> events(reads.size());
            mgi::OnExit raiiEventsHandle([&]()
                                         { for(auto event : events) clReleaseEvent(event); });
            if (isHostAccessable(entry.type))
            {
                size_t index = 0;
                // This is shit, have locally cached versions
                auto clearData = (ClearReadDataGlobal *)malloc(sizeof(ClearReadDataGlobal));
                clearData->queue = queue;
                clearData->memory = (cl_mem)memory.internal;
                readLock.customData = clearData;
                readLock.releaseFunction = &clearGlobalReadLock;
                for (const auto &info : reads)
                {
                    cl_int error{};
                    const auto size = info.size == SIZE_MAX ? entry.memSize - info.offset : info.size;
                    assert(info.offset + size <= entry.memSize);
                    const auto ptr = clEnqueueMapBuffer(queue, (cl_mem)memory.internal, false, CL_MAP_READ, info.offset, size,
                                                        0, nullptr, events.data() + index++, &error);
                    MGI_ERROR_CHECK(error, "Could not map global at offset %u with size %u",
                                    return {},
                                    info.offset, size);
                    readLock.ptr.push_back(ptr);
                }
            }
            else
            {
                readLock.releaseFunction = &clearCopyReadLock;
                std::vector<size_t> beginOffset(reads.size());
                size_t slabAllocated = 0;
                static constexpr size_t ALIGNMENT = 64; // TODO Revisit
                for (size_t i = 0; i < reads.size(); i++)
                {
                    const auto &info = reads[i];
                    auto oldSize = info.size;
                    if(oldSize == SIZE_MAX) {
                        oldSize = entry.memSize - info.offset;
                    }
                    assert(info.offset + oldSize <= entry.memSize);
                    // Alignment
                    oldSize += ALIGNMENT - (oldSize % ALIGNMENT);
                    beginOffset[i] = slabAllocated;
                    slabAllocated += oldSize;
                }

                cl_int error{}; // TODO Use cached staging if possible or requested
                const auto stagingBuffer = clCreateBuffer(init.context.get(), toOCLMemoryType(MemoryType::Global), slabAllocated, nullptr, &error);
                MGI_ERROR_CHECK(error, "Could not create staging buffer!", return {});

                auto clearData = (ClearReadDataCopy *)malloc(sizeof(ClearReadDataCopy));
                clearData->stagingBuffer = stagingBuffer;
                readLock.customData = clearData;

                for (size_t i = 0; i < reads.size(); i++)
                {
                    const auto &info = reads[i];
                    const auto offset = beginOffset[i];
                    const auto size = info.size == SIZE_MAX ? (entry.memSize - info.offset) : info.size;
                    MGI_ERROR_CHECK(clEnqueueCopyBuffer(queue, (cl_mem)memory.internal, stagingBuffer, info.offset, offset, size, 0, nullptr, events.data() + i),
                                    "Copy to staging for read failed!", {free(clearData); return {}; });
                }
                cl_event mapEvent{};
                const auto ptr = clEnqueueMapBuffer(queue, stagingBuffer, true, CL_MAP_READ, 0, slabAllocated, events.size(), events.data(),
                                                    &mapEvent, &error);
                MGI_DB_CHECK(error, "Could not map staging buffer for read!");
                for (size_t i = 0; i < reads.size(); i++)
                {
                    readLock.ptr.push_back((uint8_t *)ptr + beginOffset[i]);
                }
                MGI_DB_CHECK(clWaitForEvents(1, &mapEvent), "Wait event failed!");
            }
            MGI_DB_CHECK(clWaitForEvents(events.size(), events.data()), "Wait event failed!");
            return readLock;
        }

        inline void writeMemory(Memory memory, span<const BufferUpdateInfo> updates)
        {
            if (updates.empty())
                return;
            const auto queue = selectQueue();
            const auto buffer = (cl_mem)memory.internal;
            MemoryEntry entry;
            if (!memoryInfo.tryGet(memory, entry))
            {
                LOG(V0_CRIT, "writeMemory on an unknown or already freed memory!\n");
                assert(false);
                return;
            }
            if (isHostAccessable(entry.type))
            {
                std::vector<cl_event> events(updates.size());
                mgi::OnExit raiiEventsHandle([&]()
                                             { for(auto event : events) clReleaseEvent(event); });
                size_t idx = 0;
                std::lock_guard lockWrite(entry.state->mutex);
                if (entry.state->freed)
                {
                    LOG(V0_CRIT, "writeMemory on a memory that was freed concurrently!\n");
                    assert(false);
                    return;
                }
                for (const auto &info : updates)
                {
                    MGI_DB_CHECK(clEnqueueWriteBuffer(queue, buffer, false, info.destinationOffset, info.size, info.data, 0, nullptr, &events[idx++]),
                                 "Could not enqueue write on allocate!");
                }
                MGI_DB_CHECK(clWaitForEvents(events.size(), events.data()), "Wait for events failed!");
            }
            else
            {
                // TODO Enable staging caches
                // TODO Yeah alignment please!
                const auto wholeSize = std::accumulate(updates.begin(), updates.end(), size_t{0}, [](auto first, auto &t)
                                                       { return t.size + first; });

                cl_int error{};
                const auto stagingBuffer = clCreateBuffer(init.context.get(), toOCLMemoryType(MemoryType::Global), wholeSize, nullptr, &error);
                OnExit stagingDestroy([&]()
                                      { clReleaseMemObject(stagingBuffer); });
                MGI_DB_CHECK(error, "Failed to create staging buffer!");

                std::vector<cl_event> events(updates.size());
                mgi::OnExit raiiEventsHandle([&]()
                                             { for(auto event : events) clReleaseEvent(event); });
                size_t offset = 0;
                size_t idx = 0;
                for (const auto &info : updates)
                {
                    MGI_DB_CHECK(clEnqueueWriteBuffer(queue, stagingBuffer, false, offset, info.size, info.data, 0, nullptr, &events[idx++]),
                                 "Could not enqueue write on allocate!");
                    offset += info.size;
                }
                MGI_DB_CHECK(clWaitForEvents(events.size(), events.data()), "Wait for events failed!");
                for (auto event : events)
                    clReleaseEvent(event);
                // The handles are gone; null them so the scope-exit guard cannot release them twice.
                std::fill(events.begin(), events.end(), nullptr);
                // TODO Check if this locking is smart!
                std::lock_guard lockWrite(entry.state->mutex);
                if (entry.state->freed)
                {
                    LOG(V0_CRIT, "writeMemory on a memory that was freed concurrently!\n");
                    assert(false);
                    return;
                }
                offset = 0;
                idx = 0;
                for (const auto &info : updates)
                {
                    MGI_DB_CHECK(clEnqueueCopyBuffer(queue, stagingBuffer, buffer, offset, info.destinationOffset, info.size, 0, nullptr, &events[idx++]),
                                 "Copy buffer in allocation failed!");
                    offset += info.size;
                }
                MGI_DB_CHECK(clWaitForEvents(events.size(), events.data()), "Wait for events failed!");
            }
        }

        std::vector<Task> queueTasks(span<const TaskInfo> tasks, const TaskStrategy &strategy = {})
        {
            const auto queue = selectQueue();
            std::vector<Task> returnTasks(tasks.size());
            uint32_t index{};
            std::vector<cl_event> dependencyNext;
            for (const auto &task : tasks)
            {
                // Cache is reused! To bad!
                const auto mainKernel = selectKernel(task.function, task.kernel);
                uint32_t argID = 0;
                for (auto desc : task.descriptor.memory)
                {
                    MGI_DB_CHECK(!(bool)desc, "Descriptor memory is not valid! ID: %u", argID);
                    MGI_DB_CHECK(clSetKernelArg(mainKernel.kernel, argID++, sizeof(cl_mem), &desc),
                                 "Could not set kernel %s arguments for descriptors!", task.function.c_str());
                }
                dependencyNext.clear();
                if (strategy.type == TaskStrategyType::Lockstep && index != 0)
                {
                    dependencyNext.push_back(((cl_event *)returnTasks.data())[index - 1]);
                }
                if (!task.waitForTasks.empty())
                {
                    const auto last = dependencyNext.size();
                    dependencyNext.resize(last + task.waitForTasks.size());
                    std::copy((cl_event *)task.waitForTasks.data(),
                              (cl_event *)task.waitForTasks.data() + task.waitForTasks.size(), dependencyNext.begin() + last);
                }
                // Must be nullptr ... to bad that the api is shit!
                cl_event *dependencyChain = dependencyNext.empty() ? nullptr : dependencyNext.data();
                // On failure this task and every task after it keep an invalid handle (Task{}), the earlier ones are valid.
                MGI_ERROR_CHECK(clEnqueueNDRangeKernel(queue, mainKernel.kernel, 3, nullptr, task.range, task.groupSizes, dependencyNext.size(),
                                                       dependencyChain, (cl_event *)(returnTasks.data() + index)),
                                "Could not enqueue kernel %s", { returnTasks[index] = Task{}; return returnTasks; }, task.function.c_str());
                index++;
            }
            return returnTasks;
        }
        
        void waitTasks(span<const Task> tasks)
        {
            MGI_DB_CHECK(clWaitForEvents(tasks.size(), (cl_event *)tasks.data()), "Wait Tasks failed!");
        }

        std::vector<TaskStatus> queueWaitTasks(span<const TaskInfo> taskInfos, const TaskStrategy &strategy = {})
        {
            const auto tasks = queueTasks(taskInfos, strategy);
            waitTasks(tasks);
            for(const auto t : tasks) freeObj(t);
            return std::vector(tasks.size(), TaskStatus::Complete);
        }

        std::vector<TaskStatus> getStatus(span<const Task> tasks)
        {
            cl_int value = 0;
            std::vector<TaskStatus> status(tasks.size());
            cl_int index = 0;
            for (const auto t : tasks)
            {
                // CL_COMPLETE is 0, so a failed query must not fall through to toTaskStatus(value).
                MGI_ERROR_CHECK(clGetEventInfo((cl_event)t.internal, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(value), &value, nullptr),
                                "Could not get event info!", { status[index++] = TaskStatus::Error; continue; });
                status[index++] = toTaskStatus(value);
            }
            return status;
        }
    
        Task copyMemory(Memory source, Memory destination, span<const MemoryCopyInfo> copyInfos) {
            
            const auto queue = selectQueue();
            std::vector<cl_event> events(copyInfos.size());
            mgi::OnExit raiiEventsHandle([&]()
                                         { for(auto event : events) clReleaseEvent(event); });
            size_t index = 0;
            for (const auto &info : copyInfos)
            {
                assert(source && destination && "Source or destination memory is not valid!");
                MGI_DB_CHECK(clEnqueueCopyBuffer(queue, (cl_mem)source.internal, (cl_mem)destination.internal, info.srcOffset, info.destOffset, info.size, 0, nullptr, &events[index++]),
                             "Could not enqueue copy buffer!");
            }
            cl_event userEvent = nullptr;
            MGI_ERROR_CHECK(clEnqueueMarkerWithWaitList(queue, events.size(), events.data(), &userEvent),
                            "Could not create user event!", return Task{});
            return Task{(size_t)userEvent};
        }

        void copyMemoryWait(Memory source, Memory destination, span<const MemoryCopyInfo> copyInfos) {
            const auto task = copyMemory(source, destination, copyInfos);
            MGI_DB_CHECK(clWaitForEvents(1, (cl_event *)&task.internal), "Wait for copy memory failed!");
            freeObj(task);
        }

        inline void freeObj(Memory memory) {
            // Unpublish first: new lookups fail from here on. Threads that already looked the memory up
            // hold their own reference to the state, so the mutex stays valid for them.
            const auto entry = memoryInfo.extract(memory);
            if (!entry.state)
            {
                LOG(V0_CRIT, "freeObj on an unknown or already freed memory!\n");
                assert(false);
                return;
            }
            // Wait for every ReadLock and writer, then mark the memory so late arrivals back off.
            std::lock_guard<std::shared_mutex> guard(entry.state->mutex);
            entry.state->freed = true;
            MGI_DB_CHECK(clReleaseMemObject((cl_mem)memory.internal), "Free failed!");
        }

        inline void freeObj(Task task) {
            MGI_DB_CHECK(clReleaseEvent((cl_event)task.internal), "Free failed!");
        }
    };

    // Some implementations (e.g. PoCL's CUDA driver) refuse out-of-order queues. An in-order
    // queue then runs the same commands, in submission order.
    inline cl::CommandQueue createQueue(const cl::Context &context, const cl::Device &device,
                                        cl_command_queue_properties flags)
    {
        cl_int error = CL_SUCCESS;
        cl::CommandQueue queue;
#if defined(CL_HPP_ENABLE_EXCEPTIONS)
        try
        {
            queue = cl::CommandQueue(context, device, flags, &error);
        }
        catch (const cl::Error &e)
        {
            if (e.err() != CL_INVALID_QUEUE_PROPERTIES)
                throw;
            error = e.err();
        }
#else
        queue = cl::CommandQueue(context, device, flags, &error);
#endif
        if (error != CL_INVALID_QUEUE_PROPERTIES)
            return queue;
        LOG(V2_INFO, "The device refuses out-of-order queues; using an in-order queue\n");
        return cl::CommandQueue(context, device, 0);
    }

    inline OCLSetup initMGI(const InitInfo &info = {})
    {
        OCLSetup setup;
        std::vector<cl::Platform> platforms;
        cl::Platform::get(&platforms);
        cl::Platform usedPlatform;
        for (auto platform : platforms)
        {
            setup.devicesUsed.clear();
            const auto profile = platform.getInfo<CL_PLATFORM_PROFILE>();
            if (profile != "FULL_PROFILE")
                continue;
            platform.getDevices(CL_DEVICE_TYPE_GPU, &setup.devicesUsed);
            if (setup.devicesUsed.empty())
            {
                LOG(V4_VVER, "Platform has no GPU devices!\n");
                continue;
            }
            usedPlatform = platform;
            break;
        }
        if (usedPlatform() == nullptr)
        {
            LOG(V0_CRIT, "Could not find full platform with devices!\n");
            throw std::runtime_error("Could not find full platform with devices!");
        }
#ifdef DEBUG
        const auto profile = usedPlatform.getInfo<CL_PLATFORM_PROFILE>();
        LOG(V5_DEBG, "Platform profile: %s\n", profile.c_str());
        const auto version = usedPlatform.getInfo<CL_PLATFORM_VERSION>();
        LOG(V5_DEBG, "Platform version: %s\n", version.c_str());
        const auto name = usedPlatform.getInfo<CL_PLATFORM_NAME>();
        LOG(V5_DEBG, "Platform: %s\n", name.c_str());
        const auto extNames = usedPlatform.getInfo<CL_PLATFORM_EXTENSIONS>();
        LOG(V5_DEBG, "Extensions: %s\n", extNames.c_str());
#endif

        setup.platform = usedPlatform;

        const cl_platform_id platformID = usedPlatform();
        const auto contextFlags = Build<cl_context_properties>().with(CL_CONTEXT_PLATFORM, platformID);
        setup.context = cl::Context(setup.devicesUsed, contextFlags.value);

        const cl_command_queue_properties queueFlags = CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE;
        size_t deviceID = 0;
        setup.queues.resize(setup.devicesUsed.size());
        for (const auto &device : setup.devicesUsed)
        {
            auto &deviceQueues = setup.queues[deviceID++];
#ifdef DEBUG
            const auto deviceName = device.getInfo<CL_DEVICE_NAME>();
            LOG(V5_DEBG, "Device %u: %s\n", deviceID, deviceName.c_str());
            cl_int cppVersion = 0;
#endif
            for (const auto priority : info.queuePriorities)
            {
                if (priority != 1.0f)
                    LOG(V1_WARN, "Currently priorities other then 1.0f are unsupported\n");
                deviceQueues.emplace_back(createQueue(setup.context, device, queueFlags));
            }
        }
        return setup;
    }
}