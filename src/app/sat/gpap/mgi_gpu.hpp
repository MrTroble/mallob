#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <gpap/gpu_api.hpp>

#include "mgi/DeferredAPI.hpp"

// GPAP's GPU socket (gpap::Gpu) over MGI, the Mallob GPU Interface: GPAP's engine runs its OpenCL
// kernels (GPAP's cpp/kernels/bcp.cl) through MGI's kernel loader and task queue, by GPAP's own
// launch rules (gpap/opencl_launch.hpp).
//
// MGI's defects are worked around here, not fixed:
//  * MGI's queue may run out of order, and its transfers do not wait for queued kernels. So every
//    launch waits for the previous one, and every transfer first waits for the last launch.
//  * MGI's reads and writes of device-only memory leaked a staging buffer each, and its freeObj did not
//    release a buffer (both fixed in MGI since). So host transfers go through one persistent host-visible
//    bounce buffer, copied to and from on the device, and free() keeps a buffer, and alloc() first hands out the
//    smallest kept buffer that fits and is at most twice the size asked. A new buffer is allocated
//    up to a quarter larger than asked, so near sizes share a size class. The device memory held
//    (deviceBytes) then grows only with the sizes seen, but it is not bounded by the budget: the
//    budget, which alloc() enforces and the grant reports, counts the bytes asked for in use, not the
//    rounding or the buffers kept.
//  * MGI waits for a task in the OpenCL driver, and NVIDIA's spins there, taking a core while the GPU
//    works. So on NVIDIA sync() flushes the launch's queue and polls its status, sleeping between polls.
//  * Without MALLOB_ASSERT, MGI ignores the errors its calls return. So run() refuses a launch MGI
//    could not queue, and a launch that failed on the device fails the next transfer.
//
// Not thread-safe, like the engine that owns it. `api` must outlive it.
class MgiGpu final : public gpap::Gpu {
public:
    static constexpr size_t kBounceBytes = size_t(8) << 20;
    // The largest buffer when MGI cannot tell the devices' own limit: what OpenCL guarantees (a quarter
    // of the memory) on any GPU with 4 GiB or more.
    static constexpr int64_t kMaxBufferBytes = int64_t(1) << 30;

    // Loads `kernelFile` (a path relative to MALLOB_SUBPROC_DISPATCH_PATH) and allocates the bounce
    // buffer and the null buffer. `memBytes` is the plug's memory budget: memory() grants GPAP what
    // of it this plug does not hold yet, the bounce buffer included.
    // On failure *out stays empty: GPAP_ERR_KERNEL if the kernels do not load.
    static gpap_status open(mgi::DeferredAPI &api, size_t memBytes, std::unique_ptr<MgiGpu> *out,
                            const std::string &kernelFile = "gpap_kernel/bcp.cl");
    ~MgiGpu() override;

    const char *backend() const override { return "mgi"; }
    const char *device_name() const override { return "MGI"; }
    gpap_status make_current() override { return GPAP_OK; }
    gpap_status memory(gpap::GpuMemory *out) override;
    // The largest buffer alloc() takes: the budget, and at most the largest buffer every device of MGI's
    // context holds (MGI aborts the process on a failed allocation), or kMaxBufferBytes if MGI cannot tell.
    int64_t maxBufferBytes() const;
    // A plug for one engine on this plug's device, buffers and kernels. gpap::engine_create_on
    // owns the plug it is given, so a host that creates engines one after another passes this one
    // instead. Every call goes to this MgiGpu, which must outlive the engine.
    std::unique_ptr<gpap::Gpu> share();
    // Bytes this plug holds on the device: the bounce and null buffers, and every buffer it took
    // from MGI, in use or kept for reuse.
    int64_t deviceBytes() const { return onDevice_; }
    // What this plug did since it opened: host transfers each way (a launch's new parameter block
    // is an upload too), device-to-device copies (copy(), and the view a launch makes of each offset
    // argument), kernel launches, and the time spent waiting for the device to finish a launch.
    struct Traffic {
        int64_t uploads = 0, bytesUp = 0;
        int64_t downloads = 0, bytesDown = 0;
        int64_t copies = 0, bytesCopied = 0;
        int64_t launches = 0;
        double waitSeconds = 0;
    };
    const Traffic &traffic() const { return traffic_; }
    // Whether it waits for a launch by polling and sleeping (true) or in the driver (false).
    bool pollsWhileWaiting() const { return pollWaits_; }

    gpap_status alloc(size_t bytes, gpap::GpuMem *out) override;
    void free(gpap::GpuMem m) override;
    gpap_status zero(gpap::GpuMem m, size_t bytes) override;
    gpap_status upload(gpap::GpuMem dst, const void *src, size_t bytes) override;
    gpap_status download(void *dst, gpap::GpuMem src, size_t offset, size_t bytes) override;
    gpap_status copy(gpap::GpuMem dst, gpap::GpuMem src, size_t bytes) override;
    gpap_status adopt(uintptr_t foreign, gpap::GpuMem *out) override;

    bool has_kernel(const char *key) const override;
    gpap_status run(const char *key, int64_t n0, int64_t n1,
                    std::initializer_list<gpap::GpuArg> args) override;

private:
    struct ParamBlock {
        std::vector<int64_t> values;
        gpap::GpuMem mem;
    };
    struct Buffer {
        size_t bytes;      // as alloc() was asked, at least 16
        size_t allocated;  // its size class: what MGI allocated
    };

    MgiGpu(mgi::DeferredAPI &api, size_t memBytes, int64_t deviceMaxBuffer, mgi::Kernel kernel, mgi::Memory bounce,
           mgi::Memory nullBuffer);

    // Waits for the last launch, then frees the offset views of finished launches. GPAP_ERR_CUDA if
    // that launch failed.
    gpap_status sync();
    // Waits for `task`. On NVIDIA (pollWaits_) it sleeps between polls: the driver's own wait (MGI's
    // waitTasks) spins, which takes a core from the solvers. Other drivers wait themselves: PoCL's launches
    // complete only while a thread waits on them.
    void waitWithoutSpinning(mgi::Task task);
    static constexpr int kPollMicros = 50;
    bool pollWaits_ = false;   // MGI runs on NVIDIA's OpenCL
    // The device copy of a parameter block, kept for reuse (at most 8 per kernel).
    gpap_status paramBlock(const std::string &key, const std::vector<int64_t> &values,
                           gpap::GpuMem *out);
    // A new buffer holding `src` from `offset` on, for a kernel's offset argument.
    gpap_status view(gpap::GpuMem src, size_t offset, gpap::GpuMem *out);

    mgi::DeferredAPI &api_;
    const size_t memBytes_;
    const int64_t deviceMaxBuffer_;   // the devices' largest buffer, or kMaxBufferBytes
    const mgi::Kernel kernel_;
    const mgi::Memory bounce_;   // Global (host-visible), kBounceBytes
    const mgi::Memory null_;     // 16 bytes: what a kernel gets for a "no buffer" argument
    mgi::Task last_;             // the last launch, if any
    std::vector<gpap::GpuMem> views_;                  // offset views, freed at the next sync()
    std::unordered_map<gpap::GpuMem, Buffer> sizes_;   // every buffer alloc() handed out
    std::map<size_t, std::vector<gpap::GpuMem>> spare_;   // freed buffers, by size class
    int64_t held_ = 0;           // bytes this plug holds: the bounce and null buffers, and sizes_
    int64_t onDevice_ = 0;       // deviceBytes()
    Traffic traffic_;
    std::unordered_map<std::string, std::vector<ParamBlock>> params_;   // per kernel, oldest first
};
