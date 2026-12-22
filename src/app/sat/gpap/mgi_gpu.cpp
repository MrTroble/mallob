#include "app/sat/gpap/mgi_gpu.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <thread>

#include <gpap/opencl_launch.hpp>

#include "util/logger.hpp"

namespace {

// GPAP's launch rules for bcp.cl (gpap/opencl_launch.hpp) take the device's largest work group.
// MGI cannot query it; every NVIDIA GPU allows 256, the largest group the rules ask for.
constexpr size_t kMaxGroup = 256;

// Parameter blocks kept per kernel: a sweep launches the same kernel with the same few blocks.
constexpr size_t kParamBlocksPerKernel = 8;

mgi::Memory asMemory(gpap::GpuMem m) {
    mgi::Memory memory;
    memory.internal = (size_t)m;
    return memory;
}

template <typename T>
mgi::span<const T> one(const T &value) {
    return mgi::span<const T>(&value, 1);
}

// MgiGpu::share's plug: every call goes to the MgiGpu, which it does not own.
class SharedPlug final : public gpap::Gpu {
public:
    explicit SharedPlug(gpap::Gpu &g) : g_(g) {}
    const char *backend() const override { return g_.backend(); }
    const char *device_name() const override { return g_.device_name(); }
    gpap_status make_current() override { return g_.make_current(); }
    gpap_status memory(gpap::GpuMemory *out) override { return g_.memory(out); }
    gpap_status alloc(size_t bytes, gpap::GpuMem *out) override { return g_.alloc(bytes, out); }
    gpap_status alloc_rows(size_t rows, size_t rowBytes, gpap::GpuMem *out) override {
        return g_.alloc_rows(rows, rowBytes, out);
    }
    void free(gpap::GpuMem m) override { g_.free(m); }
    gpap_status zero(gpap::GpuMem m, size_t bytes) override { return g_.zero(m, bytes); }
    gpap_status upload(gpap::GpuMem dst, const void *src, size_t bytes) override { return g_.upload(dst, src, bytes); }
    gpap_status download(void *dst, gpap::GpuMem src, size_t offset, size_t bytes) override {
        return g_.download(dst, src, offset, bytes);
    }
    gpap_status copy(gpap::GpuMem dst, gpap::GpuMem src, size_t bytes) override { return g_.copy(dst, src, bytes); }
    gpap_status adopt(uintptr_t foreign, gpap::GpuMem *out) override { return g_.adopt(foreign, out); }
    bool has_kernel(const char *key) const override { return g_.has_kernel(key); }
    gpap_status run(const char *key, int64_t n0, int64_t n1, std::initializer_list<gpap::GpuArg> args) override {
        return g_.run(key, n0, n1, args);
    }
    double stated_clock_hz() const override { return g_.stated_clock_hz(); }
    int32_t resident_warps() const override { return g_.resident_warps(); }
    bool kernel_timeout() const override { return g_.kernel_timeout(); }

private:
    gpap::Gpu &g_;
};

}  // namespace

std::unique_ptr<gpap::Gpu> MgiGpu::share() {
    return std::unique_ptr<gpap::Gpu>(new SharedPlug(*this));
}

gpap_status MgiGpu::open(mgi::DeferredAPI &api, size_t memBytes, std::unique_ptr<MgiGpu> *out,
                         const std::string &kernelFile) {
    out->reset();
    const mgi::Kernel kernel = api.loadKernel(kernelFile);
    if (!kernel) {
        LOG(V1_WARN, "[MgiGpu] cannot load the GPAP kernels from %s\n", kernelFile.c_str());
        gpap::set_error("MGI cannot load the GPAP kernels from %s", kernelFile.c_str());
        return GPAP_ERR_KERNEL;
    }
    const std::vector<mgi::AllocationInfo> infos = {
        mgi::AllocationInfo::from(mgi::MemoryType::Global, kBounceBytes),
        mgi::AllocationInfo::from(mgi::MemoryType::DeviceLocal, 16)};
    const auto memories = api.allocate(infos);
    if (memories.size() != 2 || !memories[0] || !memories[1]) {
        LOG(V1_WARN, "[MgiGpu] cannot allocate the bounce buffer\n");
        gpap::set_error("MGI cannot allocate the bounce buffer");
        return GPAP_ERR_MEMORY;
    }
    int64_t deviceMaxBuffer = kMaxBufferBytes;
#ifdef MGI_API_OCL_HOST
    if (const size_t device = api.maxAllocationSize(); device > 0) deviceMaxBuffer = (int64_t)device;
#endif
    out->reset(new MgiGpu(api, memBytes, deviceMaxBuffer, kernel, memories[0], memories[1]));
#ifdef MGI_API_OCL_HOST
    (*out)->pollWaits_ = api.onNvidia();
#endif
    LOG(V3_VERB, "[MgiGpu] waits for a launch %s\n",
        (*out)->pollWaits_ ? "by polling, sleeping between polls" : "in the driver");
    return GPAP_OK;
}

MgiGpu::MgiGpu(mgi::DeferredAPI &api, size_t memBytes, int64_t deviceMaxBuffer, mgi::Kernel kernel,
               mgi::Memory bounce, mgi::Memory nullBuffer)
    : api_(api), memBytes_(memBytes), deviceMaxBuffer_(deviceMaxBuffer), kernel_(kernel), bounce_(bounce), null_(nullBuffer),
      held_((int64_t)kBounceBytes + 16) {}

MgiGpu::~MgiGpu() {
    sync();
    for (auto &kv : params_)
        for (const ParamBlock &p : kv.second) free(p.mem);
    api_.freeObj(bounce_);
    api_.freeObj(null_);
}

gpap_status MgiGpu::memory(gpap::GpuMemory *out) {
    // MGI cannot measure memory: the budget is all there is. GPAP sizes its batches by the GRANT,
    // what this plug does not hold yet, and keeps no margin under it.
    *out = gpap::GpuMemory{};
    out->total = (int64_t)memBytes_;
    out->free = std::max<int64_t>((int64_t)memBytes_ - held_, 0);
    out->source = gpap::GpuMemory::GRANT;
    out->max_buffer = maxBufferBytes();
    out->max_pieces = 1;   // a row buffer stays one buffer: bcp.cl is compiled for one piece
    return GPAP_OK;
}

int64_t MgiGpu::maxBufferBytes() const {
    // MGI aborts on a failed allocation, so stay inside what the devices allow in one buffer.
    return std::min((int64_t)memBytes_, deviceMaxBuffer_);
}

gpap_status MgiGpu::alloc(size_t bytes, gpap::GpuMem *out) {
    // GPAP keeps its buffers under memory()'s max_buffer and its grant, but MGI aborts the
    // process on a failed allocation, so refuse anything past them here as well.
    if ((int64_t)bytes > maxBufferBytes()) {
        gpap::set_error("MGI: a buffer of %zu bytes is past the MGI plug's %lld-byte limit", bytes,
                        (long long)maxBufferBytes());
        return GPAP_ERR_MEMORY;
    }
    const size_t size = std::max<size_t>(bytes, 16);   // MGI asserts on a zero-size buffer
    // The budget holds for all the bytes in use, not only for one buffer: GPAP checks no budget on
    // a host's plug, and the buffers it takes before it sizes a batch (the formula's) meet only this.
    if (held_ + (int64_t)size > (int64_t)memBytes_) {
        gpap::set_error("MGI: a buffer of %zu bytes would put the MGI plug past its %zu-byte budget "
                        "(%lld bytes in use)", bytes, memBytes_, (long long)held_);
        return GPAP_ERR_MEMORY;
    }
    const auto memories = api_.allocate(one(mgi::AllocationInfo::from(mgi::MemoryType::DeviceLocal, size)));
    if (memories.size() != 1 || !memories[0]) {
        LOG(V1_WARN, "[MgiGpu] allocating %zu bytes failed\n", size);
        gpap::set_error("MGI: allocating %zu bytes failed", size);
        *out = 0;
        return GPAP_ERR_MEMORY;
    }
    *out = (gpap::GpuMem)memories[0].internal;
    sizes_[*out] = size;
    held_ += (int64_t)size;
    return GPAP_OK;
}

void MgiGpu::free(gpap::GpuMem m) {
    const auto it = sizes_.find(m);
    if (it == sizes_.end()) return;
    // Released now: MGI queues a launch when run() is called, and OpenCL deletes a released buffer
    // only after the commands queued with it have finished.
    api_.freeObj(asMemory(m));
    held_ -= (int64_t)it->second;
    sizes_.erase(it);
}

void MgiGpu::waitWithoutSpinning(mgi::Task task) {
#ifdef MGI_API_OCL_HOST
    if (pollWaits_) {
        const cl_event event = (cl_event)task.internal;
        // MGI never flushes its queue, and a launch that is only polled may stay in it for good. So without a
        // flush, no polling: MGI's own wait below flushes.
        cl_command_queue queue = nullptr;
        const bool flushed = clGetEventInfo(event, CL_EVENT_COMMAND_QUEUE, sizeof(queue), &queue, nullptr) ==
                                 CL_SUCCESS && queue && clFlush(queue) == CL_SUCCESS;
        cl_int status = CL_QUEUED;   // then submitted, running, complete (0), or an error (negative)
        while (flushed && clGetEventInfo(event, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(status), &status, nullptr) ==
                   CL_SUCCESS && status > CL_COMPLETE)
            std::this_thread::sleep_for(std::chrono::microseconds(kPollMicros));
    }
#endif
    api_.waitTasks(one(task));   // done by now where polled: this returns at once
}

gpap_status MgiGpu::sync() {
    gpap_status st = GPAP_OK;
    if (last_) {
        const auto start = std::chrono::steady_clock::now();
        waitWithoutSpinning(last_);
        traffic_.waitSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        // Without MALLOB_ASSERT, MGI ignores the errors it gets: read the launch's own status.
        if (api_.getStatus(one(last_)).at(0) == mgi::TaskStatus::Error) {
            gpap::set_error("MGI: a kernel launch failed on the device");
            st = GPAP_ERR_CUDA;
        }
        api_.freeObj(last_);
        last_ = mgi::Task{};
    }
    for (gpap::GpuMem v : views_) free(v);
    views_.clear();
    return st;
}

gpap_status MgiGpu::zero(gpap::GpuMem m, size_t bytes) {
    if (!m || bytes == 0) return GPAP_OK;
    return run("fill_i8", (int64_t)bytes, 1, {gpap::buf(m), gpap::i32(0), gpap::i64((int64_t)bytes)});
}

gpap_status MgiGpu::copyAndWait(mgi::Memory src, size_t srcOffset, mgi::Memory dst, size_t dstOffset, size_t bytes) {
    const mgi::Task task = api_.copyMemory(src, dst, one(mgi::MemoryCopyInfo{bytes, srcOffset, dstOffset}));
    bool failed = !task;   // without MALLOB_ASSERT, MGI returns no task when the driver refuses the copy
    if (task) {
        api_.waitTasks(one(task));
        failed = api_.getStatus(one(task)).at(0) == mgi::TaskStatus::Error;
        api_.freeObj(task);
    }
    if (!failed) return GPAP_OK;
    gpap::set_error("MGI: a copy of %zu bytes failed on the device", bytes);
    return GPAP_ERR_CUDA;
}

gpap_status MgiGpu::upload(gpap::GpuMem dst, const void *src, size_t bytes) {
    if (bytes == 0) return GPAP_OK;
    if (const gpap_status st = sync(); st != GPAP_OK) return st;
    const auto *bytesIn = static_cast<const uint8_t *>(src);
    for (size_t done = 0; done < bytes; done += kBounceBytes) {
        const size_t n = std::min(kBounceBytes, bytes - done);
        const mgi::BufferUpdateInfo update{(void *)(bytesIn + done), n, 0};
        api_.writeMemory(bounce_, one(update));
        if (const gpap_status st = copyAndWait(bounce_, 0, asMemory(dst), done, n); st != GPAP_OK) return st;
    }
    traffic_.uploads++;
    traffic_.bytesUp += (int64_t)bytes;
    return GPAP_OK;
}

gpap_status MgiGpu::download(void *dst, gpap::GpuMem src, size_t offset, size_t bytes) {
    if (bytes == 0) return GPAP_OK;
    if (const gpap_status st = sync(); st != GPAP_OK) return st;
    auto *bytesOut = static_cast<uint8_t *>(dst);
    for (size_t done = 0; done < bytes; done += kBounceBytes) {
        const size_t n = std::min(kBounceBytes, bytes - done);
        if (const gpap_status st = copyAndWait(asMemory(src), offset + done, bounce_, 0, n); st != GPAP_OK) return st;
        // MGI locks each buffer while a ReadLock lives: it must be gone before the next write.
        const auto lock = api_.readMemory(bounce_, one(mgi::ReadInfo{n, 0}));
        if (lock.ptr.empty() || !lock.ptr[0]) {
            gpap::set_error("MGI could not read %zu bytes back from the GPU", n);
            return GPAP_ERR_CUDA;
        }
        std::memcpy(bytesOut + done, lock.ptr[0], n);
    }
    traffic_.downloads++;
    traffic_.bytesDown += (int64_t)bytes;
    return GPAP_OK;
}

gpap_status MgiGpu::copy(gpap::GpuMem dst, gpap::GpuMem src, size_t bytes) {
    if (bytes == 0) return GPAP_OK;
    if (const gpap_status st = sync(); st != GPAP_OK) return st;
    if (const gpap_status st = copyAndWait(asMemory(src), 0, asMemory(dst), 0, bytes); st != GPAP_OK) return st;
    traffic_.copies++;
    traffic_.bytesCopied += (int64_t)bytes;
    return GPAP_OK;
}

gpap_status MgiGpu::adopt(uintptr_t, gpap::GpuMem *) {
    gpap::set_error("the MGI plug cannot adopt a foreign device pointer (the `_dev` entry points)");
    return GPAP_ERR_ARG;
}

// MGI compiles bcp.cl as it is: one piece and no clock, so the kernels that read a clock are absent.
bool MgiGpu::has_kernel(const char *key) const {
    return gpap::opencl::kernel_available(key, kMaxGroup);
}

gpap_status MgiGpu::paramBlock(const std::string &key, const std::vector<int64_t> &values,
                               gpap::GpuMem *out) {
    std::vector<ParamBlock> &blocks = params_[key];
    for (const ParamBlock &b : blocks)
        if (b.values == values) {
            *out = b.mem;
            return GPAP_OK;
        }
    gpap::GpuMem m = 0;
    gpap_status st = alloc(values.size() * sizeof(int64_t), &m);
    if (st == GPAP_OK) st = upload(m, values.data(), values.size() * sizeof(int64_t));
    if (st != GPAP_OK) {
        free(m);
        return st;
    }
    // The upload synced, so no queued launch still reads the oldest block.
    if (blocks.size() >= kParamBlocksPerKernel) {
        free(blocks.front().mem);
        blocks.erase(blocks.begin());
    }
    blocks.push_back({values, m});
    *out = m;
    return GPAP_OK;
}

gpap_status MgiGpu::view(gpap::GpuMem src, size_t offset, gpap::GpuMem *out) {
    const auto it = sizes_.find(src);
    if (it == sizes_.end() || offset >= it->second) {
        gpap::set_error("MGI plug: an argument offset of %zu is past its buffer", offset);
        return GPAP_ERR_ARG;
    }
    const size_t bytes = it->second - offset;
    gpap::GpuMem v = 0;
    gpap_status st = alloc(bytes, &v);
    if (st != GPAP_OK) return st;
    st = sync();   // the copy must see every earlier launch
    if (st == GPAP_OK) st = copyAndWait(asMemory(src), offset, asMemory(v), 0, bytes);
    if (st != GPAP_OK) {
        free(v);
        return st;
    }
    traffic_.copies++;
    traffic_.bytesCopied += (int64_t)bytes;
    *out = v;
    return GPAP_OK;
}

gpap_status MgiGpu::run(const char *key, int64_t n0, int64_t n1,
                        std::initializer_list<gpap::GpuArg> args) {
    if (n0 <= 0 || n1 <= 0) return GPAP_OK;   // an empty extent: nothing to do
    const gpap::opencl::Spec *spec = gpap::opencl::find_spec(key);
    if (!spec || !gpap::opencl::fits(*spec, kMaxGroup)) {   // MGI asserts on a missing function
        gpap::set_error("kernel '%s' is not part of the mgi backend (bcp.cl)", key);
        return GPAP_ERR_KERNEL;
    }

    // Argument 0, the parameter block, then the buffers in order (gpap/opencl_launch.hpp). Every
    // row buffer is one buffer here, so it is one argument, and param_block marks it so.
    gpap::GpuMem prm = 0;
    gpap_status st = paramBlock(key, gpap::opencl::param_block(*spec, n0, n1, args), &prm);
    if (st != GPAP_OK) return st;

    mgi::TaskInfo task;
    task.descriptor.memory.push_back(asMemory(prm));
    std::vector<gpap::GpuMem> launchViews;   // joins views_ only once the launch is queued
    for (const gpap::GpuArg &a : args) {
        if (a.kind != gpap::GpuArg::BUF) continue;
        gpap::GpuMem m = a.mem;
        if (!m) {
            task.descriptor.memory.push_back(null_);
            continue;
        }
        if (a.offset) {
            st = view(a.mem, a.offset, &m);
            if (st != GPAP_OK) {
                for (gpap::GpuMem v : launchViews) free(v);
                return st;
            }
            launchViews.push_back(m);
        }
        task.descriptor.memory.push_back(asMemory(m));
    }

    const gpap::opencl::Launch launch = gpap::opencl::launch(*spec, n0, n1, kMaxGroup);
    task.type = mgi::TaskType::Burst;
    task.range[0] = launch.global;
    task.range[1] = 1;
    task.range[2] = 1;
    task.groupSizes[0] = launch.local;
    task.groupSizes[1] = 1;
    task.groupSizes[2] = 1;
    task.kernel = kernel_;
    task.function = gpap::opencl::function_name(key);
    if (last_) task.waitForTasks.push_back(last_);   // MGI's queue may run out of order

    const auto tasks = api_.queueTasks(one(task));
    if (!tasks.at(0)) {   // without MALLOB_ASSERT, MGI returns no task when the launch fails
        for (gpap::GpuMem v : launchViews) free(v);
        gpap::set_error("MGI could not launch kernel '%s'", key);
        return GPAP_ERR_CUDA;
    }
    if (last_) api_.freeObj(last_);
    last_ = tasks.at(0);
    traffic_.launches++;
    views_.insert(views_.end(), launchViews.begin(), launchViews.end());
    return GPAP_OK;
}
