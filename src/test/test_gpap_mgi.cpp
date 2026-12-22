// test_gpap_mgi: GPAP's engine on the GPU through MGI, checked against known answers and against
// GPAP's own OpenCL plug on the same device.
// Run from the repository root (docs/gpap.md has the build and, for WSL2, the PoCL setup):
//     build/test_gpap_mgi [instances-dir] [--compare]
// --compare also times the same probe sweeps on both plugs (compareSpeed).
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <list>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <gpap/gpap.h>
#include <gpap/gpu_api.hpp>

#include "app/sat/data/formula_compressor.hpp"
#include "app/sat/gpap/mgi_gpu.hpp"
#include "app/sat/gpap/publisher.hpp"
#include "app/sat/gpap/round_input.hpp"
#include "app/sat/job/clause_sharing_actor.hpp"
#include "app/sat/job/clause_sharing_session.hpp"
#include "app/sat/job/gpu_clause_interface.hpp"
#include "app/sat/job/inplace_sharing_aggregation.hpp"
#include "app/sat/sharing/buffer/buffer_builder.hpp"
#include "app/sat/sharing/buffer/buffer_reader.hpp"
#include "mgi/DeferredAPI.hpp"
#include "util/params.hpp"
#include "util/logger.hpp"
#include "util/random.hpp"
#include "util/sys/process.hpp"
#include "util/sys/timer.hpp"

// jemalloc (mallob's allocator) fills freed memory with junk in this binary, so a test that reads a
// buffer after its free sees the junk.
extern "C" const char *malloc_conf = "junk:true";

// abort with a message on failure: plain assert may be compiled out by NDEBUG
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "CHECK failed %s:%d: %s (gpap: %s)\n", \
    __FILE__, __LINE__, #cond, gpap_last_error()); std::abort(); } } while (0)

using Pair = std::array<int, 2>;
struct Mined {
    std::vector<int> units;    // the negations of the width-1 conflicts, sorted
    std::vector<Pair> pairs;   // width-2 conflicts after folding `units`; each pair sorted, list sorted
    bool unsat = false;        // a probe stopped with GPAP_PROBE_UNSAT
    bool operator==(const Mined &o) const { return units == o.units && pairs == o.pairs && unsat == o.unsat; }
};
// (-1 2) (-1 3) (-2 -3) (-4 -5 6) (-6 7) (-6 -7), 7 variables: literals 1 and 6 fail on their own;
// with -1 and -6 folded in, exactly the pairs (2,3) and (4,5) conflict.
const Mined kTinyExpected{{-6, -1}, {{2, 3}, {4, 5}}, false};

static gpap_formula *tinyFormula() {
    const std::vector<int32_t> lits = {-1, 2, -1, 3, -2, -3, -4, -5, 6, -6, 7, -6, -7};
    const std::vector<int32_t> lens = {2, 2, 2, 3, 2, 2};
    gpap_formula *f = nullptr;
    CHECK(gpap_formula_from_clauses(7, lits.data(), lens.data(), (int32_t)lens.size(), &f) == GPAP_OK);
    return f;
}

// One sweep over every k-subset of the free literals: the conflicting tuples (each sorted, the
// list sorted), or nothing with `*unsat` set when the formula's units already conflict.
static std::vector<std::vector<int>> sweep(gpap_engine *e, int k, bool *unsat) {
    gpap_probe *p = nullptr;
    CHECK(gpap_probe_combinations(e, nullptr, 0, k, nullptr, &p) == GPAP_OK);
    gpap_probe_stats st{};
    gpap_probe_stats_get(p, &st);
    std::vector<std::vector<int>> tuples;
    if (st.stop == GPAP_PROBE_UNSAT) {
        *unsat = true;
    } else {
        CHECK(st.exhausted == 1);
        std::vector<int32_t> flat((size_t)st.conflicts * k);
        if (st.conflicts > 0) CHECK(gpap_probe_conflicts(p, flat.data(), st.conflicts) == GPAP_OK);
        for (int64_t i = 0; i < st.conflicts; i++) {
            std::vector<int> t(flat.begin() + i * k, flat.begin() + (i + 1) * k);
            std::sort(t.begin(), t.end());
            tuples.push_back(std::move(t));
        }
        std::sort(tuples.begin(), tuples.end());
    }
    gpap_probe_free(p);
    return tuples;
}

// Width 1, fold its units in, then (maxWidth >= 2) width 2.
static Mined mine(gpap_engine *e, int maxWidth) {
    Mined m;
    for (const auto &t : sweep(e, 1, &m.unsat)) m.units.push_back(-t[0]);
    std::sort(m.units.begin(), m.units.end());
    if (m.unsat) return m;
    if (!m.units.empty()) CHECK(gpap_assume_units(e, m.units.data(), (int32_t)m.units.size()) == GPAP_OK);
    if (maxWidth >= 2)
        for (const auto &t : sweep(e, 2, &m.unsat)) m.pairs.push_back({t[0], t[1]});
    return m;
}

static void testOwnPlugKnownAnswer() {
    setenv("GPAP_BACKEND", "opencl", 1);
    gpap_formula *f = tinyFormula();
    gpap_engine *e = nullptr;
    CHECK(gpap_engine_create(f, nullptr, &e) == GPAP_OK);
    CHECK(std::string(gpap_engine_backend(e)) == "opencl");
    CHECK(mine(e, 2) == kTinyExpected);
    gpap_engine_free(e);
    gpap_formula_free(f);
    LOG(V2_INFO, "testOwnPlugKnownAnswer: ok\n");
}

// GPAP's own OpenCL plug, handed in from outside through the hook.
static void testHookWithOwnPlug() {
    setenv("GPAP_BACKEND", "opencl", 1);
    gpap_formula *f = tinyFormula();
    std::unique_ptr<gpap::Gpu> g;
    CHECK(gpap::open_gpu("opencl", 0, &g) == GPAP_OK && g);
    gpap_engine *e = nullptr;
    CHECK(gpap::engine_create_on(f, nullptr, std::move(g), &e) == GPAP_OK);
    CHECK(std::string(gpap_engine_backend(e)) == "opencl");
    CHECK(mine(e, 2) == kTinyExpected);
    gpap_engine_free(e);
    gpap_engine *none = reinterpret_cast<gpap_engine *>(1);
    CHECK(gpap::engine_create_on(f, nullptr, nullptr, &none) == GPAP_ERR_ARG && none == nullptr);
    gpap_formula_free(f);
    LOG(V2_INFO, "testHookWithOwnPlug: ok\n");
}

static std::vector<int8_t> down(gpap::Gpu &g, gpap::GpuMem m, size_t offset, size_t n) {
    std::vector<int8_t> out(n);
    CHECK(g.download(out.data(), m, offset, n) == GPAP_OK);
    return out;
}

static void testMgiGpuBasics(mgi::DeferredAPI &api) {
    using gpap::buf; using gpap::i32; using gpap::GpuMem;
    const size_t kMem = size_t(1) << 30;
    std::unique_ptr<MgiGpu> missing;
    CHECK(MgiGpu::open(api, kMem, &missing, "gpap_kernel/no_such_file.cl") == GPAP_ERR_KERNEL && !missing);
    std::unique_ptr<MgiGpu> g;
    CHECK(MgiGpu::open(api, kMem, &g) == GPAP_OK && g);
    CHECK(std::string(g->backend()) == "mgi" && std::string(g->device_name()) == "MGI");
    // The budget less what the plug holds (its bounce and null buffers), as a host's GRANT.
    gpap::GpuMemory m;
    const int64_t own = (int64_t)MgiGpu::kBounceBytes + 16;
    CHECK(g->memory(&m) == GPAP_OK && m.source == gpap::GpuMemory::GRANT && m.total == (int64_t)kMem);
    CHECK(m.free == (int64_t)kMem - own && m.max_pieces == 1);
    CHECK(m.max_buffer == std::min<int64_t>(kMem, api.maxAllocationSize()));
    CHECK(g->resident_warps() == 0 && g->stated_clock_hz() == 0.0);
    CHECK(!g->has_kernel("clock") && !g->has_kernel("queue_stop.s16.w1") && g->has_kernel("queue.s16.w1"));
    CHECK(g->has_kernel("fill_i8") && g->has_kernel("fixpoint.s16.w1") && !g->has_kernel("no_such_kernel"));
    GpuMem unused = 0;
    CHECK(g->adopt(0x1000, &unused) == GPAP_ERR_ARG);
    // A buffer past maxBufferBytes() is refused with a message: MGI would abort the process.
    CHECK(g->alloc(size_t(g->maxBufferBytes()) + 1, &unused) == GPAP_ERR_MEMORY && unused == 0);
    CHECK(std::string(gpap_last_error()).find("past the MGI plug's") != std::string::npos);

    std::vector<int8_t> a(1024);
    for (size_t i = 0; i < a.size(); i++) a[i] = int8_t(i * 7);
    GpuMem A = 0, B = 0;
    CHECK(g->alloc(1024, &A) == GPAP_OK && g->alloc(1024, &B) == GPAP_OK);
    CHECK(g->memory(&m) == GPAP_OK && m.free == (int64_t)kMem - own - 2048);   // the grant shrinks
    CHECK(g->upload(A, a.data(), a.size()) == GPAP_OK);
    CHECK(down(*g, A, 0, 1024) == a);
    CHECK(down(*g, A, 100, 100) == std::vector<int8_t>(a.begin() + 100, a.begin() + 200));
    CHECK(g->copy(B, A, 1024) == GPAP_OK && down(*g, B, 0, 1024) == a);
    CHECK(g->zero(B, 1024) == GPAP_OK && down(*g, B, 0, 1024) == std::vector<int8_t>(1024, 0));
    CHECK(g->run("fill_i8", 1000, 1, {buf(B), i32(7), i32(1000)}) == GPAP_OK);   // the engine's argument list
    std::vector<int8_t> expect(1024, 0);
    std::fill(expect.begin(), expect.begin() + 1000, 7);
    CHECK(down(*g, B, 0, 1024) == expect);

    // Empty extents and zero-byte transfers are no-ops.
    CHECK(g->run("fill_i8", 0, 1, {buf(B), i32(9), i32(0)}) == GPAP_OK);
    CHECK(g->upload(B, a.data(), 0) == GPAP_OK && g->download(a.data(), B, 0, 0) == GPAP_OK);
    CHECK(g->copy(B, A, 0) == GPAP_OK && g->zero(B, 0) == GPAP_OK && down(*g, B, 0, 1024) == expect);

    // Ten parameter blocks for one kernel, more than the 8 MgiGpu caches.
    std::vector<GpuMem> fills(10);
    for (int v = 0; v < 10; v++) {
        CHECK(g->alloc(64, &fills[v]) == GPAP_OK);
        CHECK(g->run("fill_i8", 64, 1, {buf(fills[v]), i32(v + 1), i32(64)}) == GPAP_OK);
    }
    for (int v = 0; v < 10; v++) CHECK(down(*g, fills[v], 0, 64) == std::vector<int8_t>(64, int8_t(v + 1)));

    // 20 MiB, more than the 8 MiB bounce buffer, and an offset tail. The bytes must
    // not repeat with any period that divides the chunk size, or a chunk landing in the wrong
    // place would look right: a multiplicative hash of the index.
    const size_t n = size_t(20) << 20;
    std::vector<int8_t> x(n);
    for (size_t i = 0; i < n; i++) x[i] = int8_t((uint64_t(i) * 0x9E3779B97F4A7C15ull) >> 56);
    GpuMem X = 0;
    CHECK(g->alloc(n, &X) == GPAP_OK && g->upload(X, x.data(), n) == GPAP_OK);
    CHECK(down(*g, X, 0, n) == x);
    CHECK(down(*g, X, n - 9000000, 9000000) == std::vector<int8_t>(x.end() - 9000000, x.end()));

    // An input view (an offset argument): sum_i8_to over src[40..100) with src[i] = i % 7.
    std::vector<int8_t> s(100);
    for (int i = 0; i < 100; i++) s[i] = int8_t(i % 7);
    GpuMem S = 0, O = 0;
    int32_t sum = -1;
    CHECK(g->alloc(100, &S) == GPAP_OK && g->alloc(4, &O) == GPAP_OK && g->upload(S, s.data(), 100) == GPAP_OK);
    CHECK(g->run("sum_i8_to", 1, 1, {buf(S, 40), i32(60), buf(O)}) == GPAP_OK);
    CHECK(g->download(&sum, O, 0, 4) == GPAP_OK && sum == 180);   // 295 - (5 * 21 + 0+1+2+3+4)
    CHECK(g->run("sum_i8_to", 1, 1, {buf(S), i32(100), buf(O)}) == GPAP_OK);
    CHECK(g->download(&sum, O, 0, 4) == GPAP_OK && sum == 295);   // 14 * 21 + 0 + 1
    CHECK(g->memory(&m) == GPAP_OK);
    const int64_t grantBefore = m.free;
    for (GpuMem b : {A, B, X, S, O}) g->free(b);
    for (GpuMem b : fills) g->free(b);
    // and grows back by what was freed (O's 4 bytes were allocated as MgiGpu's 16-byte minimum)
    CHECK(g->memory(&m) == GPAP_OK && m.free - grantBefore == int64_t(2048 + n + 100 + 16 + 10 * 64));
    LOG(V2_INFO, "testMgiGpuBasics: ok\n");
}

// The budget holds for everything the plug holds, not only for one buffer: GPAP checks no budget on
// a host's plug, so the buffers it takes before it sizes a batch (the formula's) meet only this one.
// A freed buffer makes room again.
static void testMgiGpuBudgetIsHard(mgi::DeferredAPI &api) {
    using gpap::GpuMem;
    const size_t kMem = size_t(9) << 20;
    const int64_t own = (int64_t)MgiGpu::kBounceBytes + 16;
    std::unique_ptr<MgiGpu> g;
    CHECK(MgiGpu::open(api, kMem, &g) == GPAP_OK && g);
    const size_t room = (size_t)((int64_t)kMem - own);
    GpuMem a = 0, b = 0;
    CHECK(g->alloc(room, &a) == GPAP_OK && a != 0);
    CHECK(g->alloc(16, &b) == GPAP_ERR_MEMORY && b == 0);
    CHECK(std::string(gpap_last_error()).find("budget") != std::string::npos);
    g->free(a);
    CHECK(g->alloc(room, &b) == GPAP_OK && b != 0);
    g->free(b);
    LOG(V2_INFO, "testMgiGpuBudgetIsHard: ok\n");
}

// A freed buffer goes back to MGI: the device memory the plug holds is what is in use, so the budget
// bounds it, also when each buffer is larger than the last (a formula that grows from round to round).
// Freeing a buffer a queued launch may still read is no error, and the launch's result stays right.
static void testMgiGpuFreeReturnsTheMemory(mgi::DeferredAPI &api) {
    using gpap::buf; using gpap::i32; using gpap::GpuMem;
    const size_t kMem = size_t(16) << 20;
    const int64_t own = (int64_t)MgiGpu::kBounceBytes + 16;
    std::unique_ptr<MgiGpu> g;
    CHECK(MgiGpu::open(api, kMem, &g) == GPAP_OK);
    CHECK(g->deviceBytes() == own);
    GpuMem m = 0;
    CHECK(g->alloc(1000, &m) == GPAP_OK && g->deviceBytes() == own + 1000);
    g->free(m);
    CHECK(g->deviceBytes() == own);
    for (size_t mib = 1; mib <= 7; mib++) {
        GpuMem b = 0;
        CHECK(g->alloc(mib << 20, &b) == GPAP_OK && g->deviceBytes() == own + (int64_t)(mib << 20));
        g->free(b);
        CHECK(g->deviceBytes() == own);
    }
#ifdef MGI_API_OCL_HOST
    // MGI itself lets go, not only the plug's count: the test holds its own reference to a buffer, so
    // the buffer outlives free(), and once free() has released MGI's reference only the test's is left.
    GpuMem mine = 0;
    CHECK(g->alloc(1000, &mine) == GPAP_OK && clRetainMemObject((cl_mem)mine) == CL_SUCCESS);
    g->free(mine);
    cl_uint refs = 0;
    CHECK(clGetMemObjectInfo((cl_mem)mine, CL_MEM_REFERENCE_COUNT, sizeof(refs), &refs, nullptr) == CL_SUCCESS);
    CHECK(refs == 1);
    clReleaseMemObject((cl_mem)mine);
#endif
    std::vector<int8_t> s(100);
    for (int i = 0; i < 100; i++) s[i] = int8_t(i % 7);
    GpuMem S = 0, O = 0;
    int32_t sum = -1;
    CHECK(g->alloc(100, &S) == GPAP_OK && g->alloc(4, &O) == GPAP_OK && g->upload(S, s.data(), 100) == GPAP_OK);
    CHECK(g->run("sum_i8_to", 1, 1, {buf(S), i32(100), buf(O)}) == GPAP_OK);
    g->free(S);
    CHECK(g->download(&sum, O, 0, 4) == GPAP_OK && sum == 295);
    g->free(O);
    LOG(V2_INFO, "testMgiGpuFreeReturnsTheMemory: ok\n");
}

// A copy the driver refuses (here one past the end of its buffer) fails the call that asked for it, and the plug can
// still be used. A build with MALLOB_ASSERT stops inside MGI instead, so there this checks nothing.
static void testMgiGpuReportsARefusedCopy(mgi::DeferredAPI &api) {
#if MALLOB_ASSERT
    (void) api;
    LOG(V2_INFO, "testMgiGpuReportsARefusedCopy: ok (nothing checked: MGI asserts in this build)\n");
#else
    std::unique_ptr<MgiGpu> g;
    CHECK(MgiGpu::open(api, size_t(16) << 20, &g) == GPAP_OK);
    gpap::GpuMem a = 0, b = 0;
    CHECK(g->alloc(1024, &a) == GPAP_OK && g->alloc(1024, &b) == GPAP_OK);
    std::vector<int8_t> host(4096, 3);
    CHECK(g->upload(a, host.data(), 4096) == GPAP_ERR_CUDA);
    CHECK(std::string(gpap_last_error()).find("copy") != std::string::npos);
    CHECK(g->copy(b, a, 4096) == GPAP_ERR_CUDA);
    CHECK(g->download(host.data(), a, 0, 4096) == GPAP_ERR_CUDA);
    CHECK(g->traffic().uploads == 0 && g->traffic().copies == 0 && g->traffic().downloads == 0);
    CHECK(g->upload(a, host.data(), 1024) == GPAP_OK && g->copy(b, a, 1024) == GPAP_OK);
    CHECK(down(*g, b, 0, 1024) == std::vector<int8_t>(1024, 3));
    g->free(a);
    g->free(b);
    LOG(V2_INFO, "testMgiGpuReportsARefusedCopy: ok\n");
#endif
}

// The largest buffer the plug takes is the devices' own limit, as MGI reports it (OpenCL's largest
// allocation on every device of MGI's context), within the budget: not a fixed 1 GiB. A buffer past
// 1 GiB is usable to its end where the device allows one.
static void testMgiGpuTakesTheDevicesLargestBuffer(mgi::DeferredAPI &api) {
    using gpap::buf; using gpap::i32; using gpap::i64; using gpap::GpuMem;
    const int64_t device = (int64_t) api.maxAllocationSize();
    CHECK(device >= (int64_t(128) << 20));   // OpenCL's floor
    std::unique_ptr<MgiGpu> g, small;
    CHECK(MgiGpu::open(api, 2 * (size_t) device, &g) == GPAP_OK && g->maxBufferBytes() == device);
    const size_t budget = size_t(64) << 20;
    CHECK(MgiGpu::open(api, budget, &small) == GPAP_OK && small->maxBufferBytes() == (int64_t) budget);
    const size_t n = size_t(5) << 28;   // 1.25 GiB
    if (device >= (int64_t) n) {
        GpuMem big = 0;
        CHECK(g->alloc(n, &big) == GPAP_OK);
        CHECK(g->run("fill_i8", (int64_t) n, 1, {buf(big), i32(7), i64((int64_t) n)}) == GPAP_OK);
        CHECK(down(*g, big, n - 16, 16) == std::vector<int8_t>(16, 7));
        g->free(big);
    } else {
        LOG(V2_INFO, "testMgiGpuTakesTheDevicesLargestBuffer: the device takes no 1.25 GiB buffer\n");
    }
    LOG(V2_INFO, "testMgiGpuTakesTheDevicesLargestBuffer: ok\n");
}

// What the plug moves and launches, for the rounds' logs: host bytes each way, device-to-device
// copies, kernel launches (a new parameter block is one more upload), and the wait for the device.
// A shared plug counts into the MgiGpu it shares.
static void testMgiGpuCountsTraffic(mgi::DeferredAPI &api) {
    using gpap::buf; using gpap::i32; using gpap::GpuMem;
    std::unique_ptr<MgiGpu> g;
    CHECK(MgiGpu::open(api, size_t(1) << 30, &g) == GPAP_OK);
    const MgiGpu::Traffic t0 = g->traffic();
    CHECK(t0.uploads == 0 && t0.bytesUp == 0 && t0.downloads == 0 && t0.bytesDown == 0);
    CHECK(t0.copies == 0 && t0.bytesCopied == 0 && t0.launches == 0 && t0.waitSeconds == 0);
    std::vector<int8_t> a(1000, 3), back(400);
    GpuMem A = 0, B = 0;
    CHECK(g->alloc(1000, &A) == GPAP_OK && g->alloc(1000, &B) == GPAP_OK);
    CHECK(g->upload(A, a.data(), 1000) == GPAP_OK);
    CHECK(g->download(back.data(), A, 100, 400) == GPAP_OK);
    CHECK(g->copy(B, A, 300) == GPAP_OK);
    MgiGpu::Traffic t = g->traffic();
    CHECK(t.uploads == 1 && t.bytesUp == 1000 && t.downloads == 1 && t.bytesDown == 400);
    CHECK(t.copies == 1 && t.bytesCopied == 300 && t.launches == 0);
    // A launch with a new parameter block uploads it first; an offset argument is a device copy.
    CHECK(g->run("fill_i8", 1000, 1, {buf(B), i32(7), i32(1000)}) == GPAP_OK);
    CHECK(g->run("fill_i8", 900, 1, {buf(B, 100), i32(5), i32(900)}) == GPAP_OK);
    t = g->traffic();
    CHECK(t.launches == 2 && t.uploads == 3 && t.copies == 2 && t.bytesCopied == 300 + 900);
    CHECK(g->download(back.data(), B, 0, 400) == GPAP_OK && back == std::vector<int8_t>(400, 7));
    CHECK(g->traffic().waitSeconds > 0 && g->traffic().downloads == 2);
    std::unique_ptr<gpap::Gpu> shared = g->share();
    CHECK(shared->upload(A, a.data(), 10) == GPAP_OK && g->traffic().bytesUp == t.bytesUp + 10);
    g->free(A);
    g->free(B);
    LOG(V2_INFO, "testMgiGpuCountsTraffic: ok\n");
}

// Whether MGI runs on NVIDIA's OpenCL: MGI takes the first full-profile platform with a GPU.
static bool mgiOnNvidia() {
    cl_uint n = 0;
    if (clGetPlatformIDs(0, nullptr, &n) != CL_SUCCESS || n == 0) return false;
    std::vector<cl_platform_id> platforms(n);
    clGetPlatformIDs(n, platforms.data(), nullptr);
    for (cl_platform_id p : platforms) {
        char profile[64] = {0}, name[256] = {0};
        cl_uint gpus = 0;
        clGetPlatformInfo(p, CL_PLATFORM_PROFILE, sizeof(profile) - 1, profile, nullptr);
        if (std::string(profile) != "FULL_PROFILE") continue;
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nullptr, &gpus) != CL_SUCCESS || gpus == 0) continue;
        clGetPlatformInfo(p, CL_PLATFORM_NAME, sizeof(name) - 1, name, nullptr);
        return std::string(name).find("NVIDIA") != std::string::npos;
    }
    return false;
}

// On NVIDIA the plug polls, and waiting for the GPU does not burn a core (that driver's own wait spins): over a
// sweep of 1,998,000 pairs the calling thread is off the CPU for at least half the time it waits, however fast the
// GPU. On any other driver the plug waits in the driver, and only the sweep's result is checked.
static void testMgiGpuWaitsWithoutSpinning(mgi::DeferredAPI &api) {
    std::vector<int32_t> lits, lens;   // 120,000 distinct clauses of 3 literals over 3,009 variables
    for (int i = 0; i < 120000; i++) {
        lits.insert(lits.end(), {i % 997 + 1, -(998 + i % 1003), 2001 + i % 1009});
        lens.push_back(3);
    }
    gpap_formula *f = nullptr;
    CHECK(gpap_formula_from_clauses(3009, lits.data(), lens.data(), (int32_t)lens.size(), &f) == GPAP_OK);
    std::unique_ptr<MgiGpu> g;
    CHECK(MgiGpu::open(api, size_t(256) << 20, &g) == GPAP_OK);
    gpap_engine *e = nullptr;
    CHECK(gpap::engine_create_on(f, nullptr, g->share(), &e) == GPAP_OK);
    std::vector<int32_t> pool;   // both signs of 1,000 variables
    for (int v = 1; v <= 1000; v++) pool.insert(pool.end(), {v, -v});
    const double waitedBefore = g->traffic().waitSeconds;
    timespec c0, c1;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c0);
    const auto start = std::chrono::steady_clock::now();
    gpap_probe *p = nullptr;
    CHECK(gpap_probe_combinations(e, pool.data(), (int32_t)pool.size(), 2, nullptr, &p) == GPAP_OK);
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c1);
    const double cpu = (double)(c1.tv_sec - c0.tv_sec) + (double)(c1.tv_nsec - c0.tv_nsec) * 1e-9;
    gpap_probe_stats st{};
    gpap_probe_stats_get(p, &st);
    gpap_probe_free(p);
    CHECK(st.probed == 1998000 && st.exhausted == 1);
    const bool polls = g->pollsWhileWaiting();
    CHECK(polls == mgiOnNvidia());
    const double waited = g->traffic().waitSeconds - waitedBefore;
    if (polls) CHECK(waited > 0 && cpu < wall - 0.5 * waited);
    gpap_engine_free(e);
    gpap_formula_free(f);
    LOG(V2_INFO, "testMgiGpuWaitsWithoutSpinning: ok (%.3f s CPU in a %.3f s sweep, waiting %.3f s %s)\n", cpu, wall,
        waited, polls ? "by polling" : "in the driver");
}

static void testMgiKnownAnswer(mgi::DeferredAPI &api) {
    gpap_formula *f = tinyFormula();
    std::unique_ptr<MgiGpu> g;
    CHECK(MgiGpu::open(api, size_t(1) << 30, &g) == GPAP_OK);
    gpap_engine *e = nullptr;
    CHECK(gpap::engine_create_on(f, nullptr, std::move(g), &e) == GPAP_OK);
    CHECK(std::string(gpap_engine_backend(e)) == "mgi");
    CHECK(mine(e, 2) == kTinyExpected);
    gpap_engine_free(e);
    gpap_formula_free(f);
    LOG(V2_INFO, "testMgiKnownAnswer: ok\n");
}

// Engines one after another on one MgiGpu (MgiGpu::share), as mallob's GPU clause interface runs
// them: each finds the known answer, and a later one holds no more device memory than the one before.
static void testSharedPlug(mgi::DeferredAPI &api) {
    std::unique_ptr<MgiGpu> g;
    CHECK(MgiGpu::open(api, size_t(1) << 30, &g) == GPAP_OK);
    gpap_formula *f = tinyFormula();
    int64_t onDevice = 0;
    for (int round = 0; round < 3; round++) {
        gpap_engine *e = nullptr;
        CHECK(gpap::engine_create_on(f, nullptr, g->share(), &e) == GPAP_OK);
        CHECK(std::string(gpap_engine_backend(e)) == "mgi");
        CHECK(mine(e, 2) == kTinyExpected);
        gpap_engine_free(e);
        if (round == 1) onDevice = g->deviceBytes();
        if (round == 2) CHECK(g->deviceBytes() == onDevice);
    }
    gpap_formula_free(f);
    LOG(V2_INFO, "testSharedPlug: ok\n");
}

// The clauses of a DIMACS file. Lines starting with 'c', and an incremental instance's 'a'
// (assumptions) lines, carry none; GPAP's own reader rejects the latter.
// `litsOut` and `lensOut`, if given, receive the clauses.
static gpap_formula *formulaFromCnf(const std::string &path, std::vector<int32_t> *litsOut = nullptr,
                                    std::vector<int32_t> *lensOut = nullptr) {
    FILE *in = std::fopen(path.c_str(), "r");
    CHECK(in != nullptr);
    int32_t numVars = 0, len = 0;
    std::vector<int32_t> lits, lens;
    for (int c = std::fgetc(in); c != EOF; c = std::fgetc(in)) {
        if (c == 'c' || c == 'a') {
            while (c != '\n' && c != EOF) c = std::fgetc(in);
        } else if (c == 'p') {
            CHECK(std::fscanf(in, " cnf %d %*d", &numVars) == 1);
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            std::ungetc(c, in);
            int32_t lit = 0;
            CHECK(std::fscanf(in, "%d", &lit) == 1);
            if (lit == 0) {
                lens.push_back(len);
                len = 0;
            } else {
                lits.push_back(lit);
                len++;
            }
        }
    }
    std::fclose(in);
    CHECK(numVars > 0 && len == 0 && !lens.empty());
    gpap_formula *f = nullptr;
    CHECK(gpap_formula_from_clauses(numVars, lits.data(), lens.data(), (int32_t)lens.size(), &f) == GPAP_OK);
    if (litsOut) *litsOut = lits;
    if (lensOut) *lensOut = lens;
    return f;
}

// Vivify the formula's first 2,000 clauses of 3+ literals on both plugs under each rule: the walk
// (window 8, the default), the walk with no shared window, and the prefix rule. The keep flags
// and the counts must match. Returns the literals each rule removed (MGI's).
static std::array<int64_t, 3> vivifyBoth(gpap_engine *own, gpap_engine *viaMgi, const std::vector<int32_t> &lits,
                                         const std::vector<int32_t> &lens) {
    std::vector<int32_t> pick;
    std::vector<int64_t> offsets{0};
    for (size_t c = 0, at = 0; c < lens.size() && offsets.size() <= 2000; at += lens[c], c++) {
        if (lens[c] < 3) continue;
        pick.insert(pick.end(), lits.begin() + at, lits.begin() + at + lens[c]);
        offsets.push_back((int64_t)pick.size());
    }
    const int64_t n = (int64_t)offsets.size() - 1;
    CHECK(n > 0);
    gpap_vivify_options rules[3] = {};
    rules[1].window = 1;
    rules[2].prefix = 1;
    std::array<int64_t, 3> removed{};
    for (int r = 0; r < 3; r++) {
        std::vector<int8_t> keepOwn(pick.size()), keepMgi(pick.size());
        gpap_vivify_stats a{}, b{};
        CHECK(gpap_vivify(own, pick.data(), offsets.data(), n, &rules[r], keepOwn.data(), &a) == GPAP_OK);
        CHECK(gpap_vivify(viaMgi, pick.data(), offsets.data(), n, &rules[r], keepMgi.data(), &b) == GPAP_OK);
        CHECK(keepOwn == keepMgi);
        CHECK(a.clauses == n && a.walked == n && a.stop == GPAP_PROBE_COMPLETE && a.tests > 0);
        CHECK(a.clauses == b.clauses && a.walked == b.walked && a.tests == b.tests && a.removed == b.removed &&
              a.shortened == b.shortened && a.stop == b.stop);
        removed[r] = b.removed;
    }
    return removed;
}

// Both engines get 1 GiB: MGI's as its plug's grant, GPAP's own plug as a memory limit on device 0
// (a limit does not apply to an engine on a host's plug).
static void testMgiMatchesOwnPlug(mgi::DeferredAPI &api, const std::string &cnf, int maxWidth, gpap_mode mode) {
    setenv("GPAP_BACKEND", "opencl", 1);
    const size_t kMem = size_t(1) << 30;
    CHECK(gpap_set_mem_limit(0, "1G") == GPAP_OK && gpap_mem_limit(0) == (int64_t)kMem);
    std::vector<int32_t> lits, lens;
    gpap_formula *f = formulaFromCnf(cnf, &lits, &lens);
    gpap_engine *own = nullptr, *viaMgi = nullptr;
    CHECK(gpap_engine_create(f, nullptr, &own) == GPAP_OK);
    std::unique_ptr<MgiGpu> g;
    CHECK(MgiGpu::open(api, kMem, &g) == GPAP_OK);
    CHECK(gpap::engine_create_on(f, nullptr, std::move(g), &viaMgi) == GPAP_OK);
    const Mined a = mine(own, maxWidth), b = mine(viaMgi, maxWidth);
    CHECK(a == b);
    CHECK(gpap_engine_mode(own) == mode && gpap_engine_mode(viaMgi) == mode);
    LOG(V2_INFO, "%s width<=%d: %zu units, %zu pairs, unsat=%d: identical\n", cnf.c_str(), maxWidth,
        b.units.size(), b.pairs.size(), (int)b.unsat);
    const std::array<int64_t, 3> removed = vivifyBoth(own, viaMgi, lits, lens);
    LOG(V2_INFO, "%s vivify: literals removed walk=%lld window1=%lld prefix=%lld: identical\n", cnf.c_str(),
        (long long)removed[0], (long long)removed[1], (long long)removed[2]);
    gpap_engine_free(own);
    gpap_engine_free(viaMgi);
    gpap_formula_free(f);
    CHECK(gpap_set_mem_limit(0, nullptr) == GPAP_OK);   // back to $GPAP_MEM_LIMIT, or none
}

// A probe sweep: the first `maxTuples` k-subsets of the free literals, `batch` per launch. Its
// wall time, and the conflicts found.
static double sweepSeconds(gpap_engine *e, int k, int64_t maxTuples, int32_t batch, int64_t *conflicts,
                           int64_t *probed) {
    gpap_probe_options o{};
    o.max_tuples = maxTuples;
    o.batch = batch;
    const auto start = std::chrono::steady_clock::now();
    gpap_probe *p = nullptr;
    CHECK(gpap_probe_combinations(e, nullptr, 0, k, &o, &p) == GPAP_OK);
    gpap_probe_stats st{};
    gpap_probe_stats_get(p, &st);
    gpap_probe_free(p);
    *conflicts = st.conflicts;
    *probed = st.probed;
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

static double since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// The same probe sweeps on GPAP's own OpenCL plug and on MgiGpu, one device, one batch size: a rough
// sense of what going through MGI costs, not a benchmark. Each sweep runs once to warm up, then
// `reps` times per plug, in alternating order; the best and the median are reported.
static void compareSpeed(mgi::DeferredAPI &api, const std::string &dir) {
    setenv("GPAP_BACKEND", "opencl", 1);
    struct Case { const char *file; int width; };
    const Case cases[] = {{"incremental/entertainment08-1.cnf", 3}, {"incremental/towers05-10.cnf", 3},
                          {"incremental/roverg10-1.cnf", 3}, {"incremental/roverg10-2.cnf", 2},
                          {"r3unknown_10k.cnf", 2}};
    const int reps = 5;
    const int64_t maxTuples = 20000000;
    std::printf("\n%-22s %7s %6s %2s %10s %6s | %6s %6s | %8s %8s %8s | %7s %7s\n", "instance", "clauses",
                "mode", "k", "tuples", "batch", "create", "(mgi)", "own s", "mgi s", "(median)", "mgi/own",
                "Mtup/s");
    for (const Case &c : cases) {
        gpap_formula *f = formulaFromCnf(dir + "/" + c.file);
        auto t = std::chrono::steady_clock::now();
        gpap_engine *own = nullptr, *viaMgi = nullptr;
        CHECK(gpap_engine_create(f, nullptr, &own) == GPAP_OK);
        const double createOwn = since(t);
        t = std::chrono::steady_clock::now();
        std::unique_ptr<MgiGpu> g;
        CHECK(MgiGpu::open(api, size_t(4) << 30, &g) == GPAP_OK);
        CHECK(gpap::engine_create_on(f, nullptr, std::move(g), &viaMgi) == GPAP_OK);
        const double createMgi = since(t);
        // One batch for both, from GPAP's memory model at 512 MiB: every buffer stays within the
        // MGI plug's limits, and both plugs run the same launches.
        const int32_t batch = gpap_compute_k_safe(gpap_engine_num_long(own), gpap_engine_num_vars(own),
                                                  int64_t(512) << 20, 65536);

        int64_t conflictsOwn = 0, conflictsMgi = 0, probedOwn = 0, probedMgi = 0;
        sweepSeconds(own, c.width, maxTuples, batch, &conflictsOwn, &probedOwn);
        sweepSeconds(viaMgi, c.width, maxTuples, batch, &conflictsMgi, &probedMgi);
        CHECK(conflictsOwn == conflictsMgi && probedOwn == probedMgi);
        std::vector<double> tOwn, tMgi;
        for (int r = 0; r < reps; r++) {
            if (r % 2 == 0) {
                tOwn.push_back(sweepSeconds(own, c.width, maxTuples, batch, &conflictsOwn, &probedOwn));
                tMgi.push_back(sweepSeconds(viaMgi, c.width, maxTuples, batch, &conflictsMgi, &probedMgi));
            } else {
                tMgi.push_back(sweepSeconds(viaMgi, c.width, maxTuples, batch, &conflictsMgi, &probedMgi));
                tOwn.push_back(sweepSeconds(own, c.width, maxTuples, batch, &conflictsOwn, &probedOwn));
            }
            CHECK(conflictsOwn == conflictsMgi && probedOwn == probedMgi);
        }
        CHECK(gpap_engine_mode(own) == gpap_engine_mode(viaMgi));
        std::sort(tOwn.begin(), tOwn.end());
        std::sort(tMgi.begin(), tMgi.end());
        const std::string name = std::string(c.file).substr(std::string(c.file).rfind('/') + 1);
        std::printf("%-22s %7d %6s %2d %10lld %6d | %5.2fs %5.2fs | %8.3f %8.3f %8.3f | %7.2f %7.1f\n",
                    name.c_str(), gpap_engine_num_clauses(own),
                    gpap_engine_mode(own) == GPAP_MODE_WAVE ? "wave" : "scalar", c.width, (long long)probedOwn,
                    batch, createOwn, createMgi, tOwn[0], tMgi[0], tMgi[reps / 2], tMgi[0] / tOwn[0],
                    probedOwn / tOwn[0] / 1e6);
        std::fflush(stdout);
        gpap_engine_free(own);
        gpap_engine_free(viaMgi);
        gpap_formula_free(f);
    }
    std::printf("own s, mgi s: the best of %d sweeps (median: MGI's); mgi/own: best over best; Mtup/s: own plug;\n"
                "create: engine creation, MGI's includes compiling bcp.cl\n", reps);
}

// AlgoGPAP's friend (algo_gpap.hpp): the formula it holds, its probing's options, its engine's root, one round
// after a failure, and test strategies in place of its work's.
class InterfaceTestAlgoGPAP {
public:
    // A copy of the formula outside the engine (GpapEngine::build frees GPAP's own copy once it built).
    static bool holdsFormula(AlgoGPAP &a) {
        auto lock = a._mtx_formula.getLock();
        return !a._formula.empty();
    }
    static const GpapProbe::Options &probeOptions(AlgoGPAP &a) {
        CHECK(a._work.probe() != nullptr);
        return a._work.probe()->options();
    }
    static GpapEngine &engine(AlgoGPAP &a) { return a._engine; }
    // The engine's root conflicts: the formula is unsatisfiable.
    static bool unsat(AlgoGPAP &a) { return a._engine.unsat(); }
    // What a round is left with when a step before its strategies fails: GPAP closed, then the strategies' turn.
    static void failThenRound(AlgoGPAP &a) {
        a.fail("a step of this round", "a failure the test makes");
        const std::vector<int> none;
        a.runRound(mgi::span<const int>(none));
    }
    // The names of its work's strategies, in order.
    static std::vector<std::string> strategyNames(AlgoGPAP &a) {
        std::vector<std::string> names;
        for (const auto &s : a._work.strategies()) names.push_back(s->name());
        return names;
    }
    static void useStrategies(AlgoGPAP &a, std::vector<std::unique_ptr<GpapStrategy>> strategies) {
        a._work._order = std::move(strategies);
        a._work._probe = nullptr;
    }
};

// A test strategy: it is due as told, notes each run in `runs` and the shared clauses' literals and zeros it saw
// (sharedSeen), and then fails, throws, marks the engine's root in conflict, stops the job, or does nothing.
class TestStrategy final : public GpapStrategy {
public:
    enum Act { kNothing, kFail, kThrow, kUnsat, kStop };
    TestStrategy(const char *name, std::vector<std::string> &runs, bool due = true, Act act = kNothing,
                 AlgoGPAP *algo = nullptr) : _name(name), _runs(runs), _due(due), _act(act), _algo(algo) {}
    const char *name() const override { return _name; }
    const char *task() const override { return "testing"; }
    bool due(const GpapRound &) const override { return _due; }
    gpap_status run(GpapRound &round, const char *&step) override {
        _runs.push_back(_name);
        sharedSeen = round.shared.size();
        switch (_act) {
        case kFail:
            step = "a test step";
            gpap::set_error("a failure the test makes");
            return GPAP_ERR_ARG;
        case kThrow: throw std::runtime_error("an exception the test throws");
        case kUnsat: round.engine.markUnsat(); return GPAP_OK;
        case kStop: _algo->requestStop(); return GPAP_OK;
        default: return GPAP_OK;
        }
    }
    size_t sharedSeen = 0;

private:
    const char *_name;
    std::vector<std::string> &_runs;
    const bool _due;
    const Act _act;
    AlgoGPAP *_algo;
};

// GpuClauseInterface's friend (gpu_clause_interface.hpp): the GPU's input, one round, its GPAP, its
// post-buffer, and its way into it.
class InterfaceTestGpuClause {
public:
    static GpapRoundInput &input(GpuClauseInterface &g) { return g._round_input; }
    static void round(GpuClauseInterface &g) { g.prepareGpuCall(); }
    static AlgoGPAP &gpap(GpuClauseInterface &g) { return g._gpap; }
    static StaticClauseStore<true> &postBuffer(GpuClauseInterface &g) { return g._post_buffer; }
    static void publish(GpuClauseInterface &g, std::vector<int> found) { g.publish(std::move(found)); }
    static GpapPublisher &publisher(GpuClauseInterface &g) { return g._publisher; }
    static bool summaryDue(const GpuClauseInterface::GpapTotals &a, const GpuClauseInterface::GpapTotals &b) {
        return GpuClauseInterface::gpapSummaryDue(a, b);
    }
};

// ClauseSharingSession's friend (clause_sharing_session.hpp): one merge of the job tree's buffers.
class InterfaceTestSharingSession {
public:
    static std::vector<int> merge(ClauseSharingSession &s, std::list<std::vector<int>> &elems) {
        return s.mergeClauseBuffersDuringAggregation(elems);
    }
};

// A job that takes part in sharing with nothing of its own.
class QuietActor : public ClauseSharingActor {
public:
    explicit QuietActor(const Parameters &p) : ClauseSharingActor(p), _p(p) {}
    int getActorJobId() const override { return 1; }
    int getActorContextId() const override { return 0; }
    int getClausesRevision() const override { return 0; }
    const char *getLabel() override { return "#1"; }
    int getNbSharingParticipants() const override { return 1; }
    int getExportVolumeMultiplier() const override { return 1; }
    void prepareSharing() override {}
    bool hasPreparedSharing() override { return true; }
    std::vector<int> getPreparedClauses(Checksum &, int &, int &, int &) override { return {}; }
    void filterSharing(int, std::vector<int> &&) override {}
    bool hasFilteredSharing(int) override { return false; }
    std::vector<int> getLocalFilter(int) override { return {}; }
    void applyFilter(int, std::vector<int> &&) override {}
    void digestSharingWithoutFilter(int, std::vector<int> &&, bool) override {}
    void returnClauses(std::vector<int> &&) override {}
    void digestHistoricClauses(int, int, std::vector<int> &&) override {}
    int getLastAdmittedNumLits() override { return 0; }
    long long getBestFoundObjectiveCost() override { return LLONG_MAX; }
    void setClauseBufferRevision(int) override {}
    void updateBestFoundSolutionCost(long long) override {}
    Parameters getClauseStoreParams() const override { return _p; }

private:
    const Parameters &_p;
};

// Zero-terminated clauses as a sorted list of clauses, each sorted.
static std::vector<std::vector<int>> sortedClauses(const std::vector<int> &lits) {
    std::vector<std::vector<int>> clauses(1);
    for (int lit : lits) {
        if (lit == 0) clauses.emplace_back();
        else clauses.back().push_back(lit);
    }
    CHECK(clauses.back().empty());
    clauses.pop_back();
    for (auto &c : clauses) std::sort(c.begin(), c.end());
    std::sort(clauses.begin(), clauses.end());
    return clauses;
}

// The GPU's input: what sharing brought since the last take, each clause once, oldest first; a trailing
// clause without its 0 is left out.
static void testRoundInputTakesEachClauseOnceInOrder() {
    GpapRoundInput in(1000);
    in.add({1, 2, 0, -3, 0});
    in.add({4, 0, 5});
    CHECK(in.take() == (std::vector<int>{1, 2, 0, -3, 0, 4, 0}));
    CHECK(in.take().empty());
    in.add({6, 0});
    CHECK(in.take() == (std::vector<int>{6, 0}));
    const GpapRoundInput::Counts c = in.counts();
    CHECK(c.clausesIn == 4 && c.litsIn == 5 && c.clausesTaken == 4 && c.litsTaken == 5);
    CHECK(c.clausesDropped == 0 && c.litsDropped == 0);
    LOG(V2_INFO, "testRoundInputTakesEachClauseOnceInOrder: ok\n");
}

// Past its cap the input drops clauses, and counts them: the oldest broadcast's first; a clause longer than the
// cap never fits.
static void testRoundInputDropsTheOldestPastItsCap() {
    GpapRoundInput in(5);
    in.add({1, 2, 3, 0});
    in.add({4, 5, 0});
    in.add({6, 7, 0});
    CHECK(in.waitingLits() == 4);
    CHECK(in.take() == (std::vector<int>{4, 5, 0, 6, 7, 0}));
    in.add({1, 2, 3, 4, 5, 6, 0});
    CHECK(in.take().empty());
    const GpapRoundInput::Counts c = in.counts();
    CHECK(c.clausesIn == 4 && c.litsIn == 13 && c.clausesTaken == 2 && c.litsTaken == 4);
    CHECK(c.clausesDropped == 2 && c.litsDropped == 9);
    LOG(V2_INFO, "testRoundInputDropsTheOldestPastItsCap: ok\n");
}

// Units go last: a broadcast holds its shortest clauses first, and past the cap each broadcast, oldest first, loses
// its longest ones until only units wait; then the oldest units go.
static void testRoundInputDropsUnitsLast() {
    GpapRoundInput in(6);
    in.add({1, 0, 2, 3, 0, 4, 5, 6, 0});   // full
    in.add({7, 0, 8, 9, 0});               // 3 more: (4 5 6) goes
    CHECK(in.waitingLits() == 6);
    in.add({10, 0, 11, 12, 13, 0});        // 4 more: (2 3), then the second broadcast's (8 9)
    CHECK(in.waitingLits() == 6);
    CHECK(in.take() == (std::vector<int>{1, 0, 7, 0, 10, 0, 11, 12, 13, 0}));
    in.add({1, 0, 2, 0, 3, 0, 4, 0});
    in.add({5, 0, 6, 0, 7, 0});            // only units wait: the oldest broadcast loses one
    CHECK(in.waitingLits() == 6);
    CHECK(in.take() == (std::vector<int>{1, 0, 2, 0, 3, 0, 5, 0, 6, 0, 7, 0}));
    const GpapRoundInput::Counts c = in.counts();
    CHECK(c.clausesIn == 14 && c.clausesTaken == 10 && c.clausesDropped == 4 && c.litsDropped == 8);
    LOG(V2_INFO, "testRoundInputDropsUnitsLast: ok\n");
}

// One thread adds while another takes: every clause comes out once, in the order it went in, or is
// counted as dropped.
static void testRoundInputLosesNothingUnderConcurrentUse() {
    GpapRoundInput in(300);   // small, and a slow taker: some clauses are dropped while others are taken
    const int n = 20000;
    std::atomic_bool done{false};
    std::thread adder([&]() {
        for (int i = 1; i <= n; i++) in.add({i, 0});
        done = true;
    });
    std::vector<int> seen;
    while (!done) {
        std::vector<int> part = in.take();
        seen.insert(seen.end(), part.begin(), part.end());
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    adder.join();
    std::vector<int> rest = in.take();
    seen.insert(seen.end(), rest.begin(), rest.end());
    int last = 0;
    for (size_t i = 0; i < seen.size(); i += 2) {
        CHECK(seen[i] > last && seen[i + 1] == 0);
        last = seen[i];
    }
    const GpapRoundInput::Counts c = in.counts();
    CHECK(c.clausesIn == n && c.clausesTaken == (int64_t)(seen.size() / 2) && c.clausesTaken + c.clausesDropped == n);
    LOG(V2_INFO, "testRoundInputLosesNothingUnderConcurrentUse: ok (%lld taken, %lld dropped)\n",
        (long long)c.clausesTaken, (long long)c.clausesDropped);
}

// The way out to sharing: a clause the store refuses waits and is offered again, first, after sharing's
// next export; every clause gets in once, in order.
static void testPublisherOffersRefusedClausesAgain() {
    GpapPublisher pub(1000);
    std::vector<std::vector<int>> store;
    std::vector<std::vector<int>> refusedOnce;
    const auto refuseFirstOffer = [&](int *lits, int len) {
        std::vector<int> c(lits, lits + len);
        if (std::find(refusedOnce.begin(), refusedOnce.end(), c) == refusedOnce.end()) {
            refusedOnce.push_back(c);
            return false;
        }
        store.push_back(c);
        return true;
    };
    pub.publish({1, 2, 0, -3, 0}, 0, refuseFirstOffer);
    CHECK(store.empty() && pub.refusals() == 2 && pub.waitingInts() == 5);
    pub.publish({4, 0}, 1, refuseFirstOffer);
    CHECK(store == (std::vector<std::vector<int>>{{1, 2}, {-3}}) && pub.waitingInts() == 2);
    pub.publish({}, 2, refuseFirstOffer);
    CHECK(store == (std::vector<std::vector<int>>{{1, 2}, {-3}, {4}}) && pub.waitingInts() == 0);
    CHECK(pub.accepted() == 3 && pub.refusals() == 3 && pub.dropped() == 0);
    LOG(V2_INFO, "testPublisherOffersRefusedClausesAgain: ok\n");
}

// Past its cap the clauses waiting to be offered again are dropped, the oldest first, and counted.
static void testPublisherDropsTheOldestPastItsCap() {
    GpapPublisher pub(4);
    const auto refuse = [](int *, int) { return false; };
    pub.publish({1, 2, 0, 3, 0, 4, 5, 0}, 0, refuse);   // 8 ints wait: (1 2) goes, 5 wait; (3) goes, 3 wait
    CHECK(pub.dropped() == 2 && pub.waitingInts() == 3);
    std::vector<int> left;
    pub.publish({}, 1, [&](int *lits, int len) { left.insert(left.end(), lits, lits + len); left.push_back(0); return true; });
    CHECK(left == (std::vector<int>{4, 5, 0}) && pub.accepted() == 1);
    LOG(V2_INFO, "testPublisherDropsTheOldestPastItsCap: ok\n");
}

// A full store has room again only after sharing exports from it: what waits is not offered on the
// passes before that export (every 10 ms when the round thread is idle), only after it.
static void testPublisherOffersAgainOnlyAfterAnExport() {
    GpapPublisher pub(1000);
    long offers = 0;
    const auto refuse = [&](int *, int) { offers++; return false; };
    pub.publish({1, 2, 0, 3, 4, 0}, 0, refuse);
    const long first = offers;
    for (int i = 0; i < 10; i++) pub.publish({}, 0, refuse);
    CHECK(offers == first && pub.waitingInts() == 6);
    pub.publish({}, 1, refuse);
    CHECK(offers > first && pub.waitingInts() == 6);
    std::vector<int> taken;
    pub.publish({}, 2, [&](int *lits, int len) { taken.insert(taken.end(), lits, lits + len); taken.push_back(0); return true; });
    CHECK(taken == (std::vector<int>{1, 2, 0, 3, 4, 0}) && pub.waitingInts() == 0);
    LOG(V2_INFO, "testPublisherOffersAgainOnlyAfterAnExport: ok\n");
}

// The store refuses by clause length (its bucket for that length is full): once it refuses one, the rest
// of that length wait, in order, without an offer, while other lengths still go in.
static void testPublisherSkipsALengthTheStoreRefused() {
    GpapPublisher pub(1000);
    long offers = 0;
    const auto noBinaries = [&](int *, int len) { offers++; return len != 2; };
    std::vector<int> found;
    for (int i = 1; i <= 100; i++) found.insert(found.end(), {i, i + 1, 0, -i, 0});
    pub.publish(std::move(found), 0, noBinaries);
    CHECK(pub.accepted() == 100 && pub.refusals() == 1 && offers == 101 && pub.waitingInts() == 300);
    std::vector<int> taken;
    pub.publish({}, 1, [&](int *lits, int len) { taken.insert(taken.end(), lits, lits + len); return true; });
    CHECK(taken.size() == 200 && taken[0] == 1 && taken[1] == 2 && taken[198] == 100 && taken[199] == 101);
    LOG(V2_INFO, "testPublisherSkipsALengthTheStoreRefused: ok\n");
}

// Only the formula's clauses reach the GPU: an incremental job's payload follows them with INT32_MAX
// and its assumptions, and -cf (compress-formula) compresses the payload.
static void testFormulaClausesFromPayload() {
    const std::vector<int> payload = {1, 2, 0, -2, 3, 0, INT32_MAX, 3, 0};
    CHECK(sortedClauses(GpuClauseInterface::formulaClauses(payload.data(), payload.size(), false)) ==
          std::vector<std::vector<int>>({{-2, 3}, {1, 2}}));
    const std::vector<int> lits = {1, 2, 0, -2, 3, 0, -3, 4, 5, 0}, assumptions = {3};
    auto out = FormulaCompressor::compress(lits.data(), lits.size(), assumptions.data(), assumptions.size());
    const std::vector<int> compressed = out.extract();
    CHECK(sortedClauses(GpuClauseInterface::formulaClauses(compressed.data(), compressed.size(), true)) ==
          std::vector<std::vector<int>>({{-3, 4, 5}, {-2, 3}, {1, 2}}));
    LOG(V2_INFO, "testFormulaClausesFromPayload: ok\n");
}

// GpuApiSource makes MGI's API on the first get() and hands out the same one after, so a job that
// never asks pays nothing. If making it throws, get() throws and the next get() tries again.
static void testApiSourceMakesOnFirstUse(mgi::DeferredAPI &api) {
    int made = 0;
    GpuApiSource s([&]() -> mgi::DeferredAPI & { made++; return api; });
    CHECK(made == 0);
    CHECK(&s.get() == &api && &s.get() == &api && made == 1);
    int asked = 0;
    GpuApiSource f([&]() -> mgi::DeferredAPI & {
        if (++asked == 1) throw std::runtime_error("no device");
        return api;
    });
    bool threw = false;
    try { f.get(); } catch (const std::runtime_error &) { threw = true; }
    CHECK(threw && &f.get() == &api && asked == 2);
    LOG(V2_INFO, "testApiSourceMakesOnFirstUse: ok\n");
}

// Sources that make their own APIs at the same time, as the preprocessing actors of
// -mono-app=SATWITHPRE do, each get one, also when they are the process's first use of OpenCL.
static void testApiSourcesMakeConcurrently() {
    const int n = 8;
    std::vector<std::unique_ptr<GpuApiSource>> sources;
    for (int i = 0; i < n; i++) sources.emplace_back(new GpuApiSource(GpuApiSource::Make()));
    std::atomic_int failed{0};
    std::vector<std::thread> threads;
    for (auto &s : sources)
        threads.emplace_back([&s, &failed]() {
            try {
                s->get();
            } catch (const std::exception &e) {
                LOG(V1_WARN, "making MGI's API failed: %s\n", e.what());
                failed++;
            }
        });
    for (auto &t : threads) t.join();
    CHECK(failed == 0);
    LOG(V2_INFO, "testApiSourcesMakeConcurrently: ok\n");
}

// A GPAP build's GPU interface makes no API when the job is created: ReBaR, which needs one at once
// and compiles a kernel, is not in a GPAP build.
static void testInterfaceMakesNoApiWhenCreated(mgi::DeferredAPI &api) {
    int made = 0;
    Parameters params;
    params.gpap.set(true);
    GpuClauseInterface g([&]() -> mgi::DeferredAPI & { made++; return api; }, params, true);
    usleep(50 * 1000);   // its round threads run: no formula yet, so no API either
    CHECK(made == 0);
    LOG(V2_INFO, "testInterfaceMakesNoApiWhenCreated: ok\n");
}

// 256 MiB: small engines keep the suite quick.
static Parameters gpapParams(bool on, int memMiB = 256, int inputLits = 1000000) {
    Parameters p;
    p.gpap.set(on);
    p.gpapMem.set(memMiB);
    p.gpapInputLits.set(inputLits);
    return p;
}
static const std::vector<int> kPayload = {-1, 2, 0, -2, 3, 0, 4, -5, 0};

// Three shared clauses, (1 2), (-2 3) and (-3 4 5), as sharing hands them to the interface.
static void shareThreeClauses(GpuClauseInterface &g) {
    std::vector<int> c1 = {1, 2}, c2 = {-2, 3}, c3 = {-3, 4, 5};
    BufferBuilder builder(-1, 256, false);
    CHECK(builder.append(Mallob::Clause(c1.data(), 2, 2)) && builder.append(Mallob::Clause(c2.data(), 2, 2)) &&
          builder.append(Mallob::Clause(c3.data(), 3, 3)));
    std::vector<int> buffer = builder.extractBuffer();
    BufferReader reader(buffer.data(), buffer.size(), 256, false);
    g.insertClausesFromSharing(reader);
}

// Two shared clauses, (1 2) and (-2 3 4), as sharing hands them to the interface.
static void shareTwoClauses(GpuClauseInterface &g) {
    std::vector<int> c1 = {1, 2}, c2 = {-2, 3, 4};
    BufferBuilder builder(-1, 256, false);
    CHECK(builder.append(Mallob::Clause(c1.data(), 2, 2)) && builder.append(Mallob::Clause(c2.data(), 3, 3)));
    std::vector<int> buffer = builder.extractBuffer();
    BufferReader reader(buffer.data(), buffer.size(), 256, false);
    g.insertClausesFromSharing(reader);
}

// -gpap=0, the default: the interface stays idle. Rounds make no API, and shared clauses are not kept.
static void testGpapOffStaysIdle(mgi::DeferredAPI &api) {
    int made = 0;
    GpuClauseInterface g([&]() -> mgi::DeferredAPI & { made++; return api; }, gpapParams(false), false);
    g.insertOriginalClauses(kPayload.data(), kPayload.size());
    shareTwoClauses(g);
    CHECK(InterfaceTestGpuClause::input(g).counts().clausesIn == 0);
    InterfaceTestGpuClause::round(g);
    const AlgoGPAP::Stats s = InterfaceTestGpuClause::gpap(g).stats();
    CHECK(made == 0 && !s.built && !s.failed && s.rounds == 0);
    LOG(V2_INFO, "testGpapOffStaysIdle: ok\n");
}

// -gpap=1: the first round after the formula came makes the API and builds the engine over the
// formula, once; a round before the formula came does neither. A round that takes shared clauses counts
// as one, with what it took.
static void testGpapBuildsEngineOnce(mgi::DeferredAPI &api) {
    int made = 0;
    GpuClauseInterface g([&]() -> mgi::DeferredAPI & { made++; return api; }, gpapParams(true), false);
    InterfaceTestGpuClause::round(g);
    CHECK(made == 0 && !InterfaceTestGpuClause::gpap(g).stats().built);
    g.insertOriginalClauses(kPayload.data(), kPayload.size());
    InterfaceTestGpuClause::round(g);
    AlgoGPAP::Stats s = InterfaceTestGpuClause::gpap(g).stats();
    CHECK(made == 1 && s.built && !s.failed && s.vars == 5 && s.clauses == 3 && s.deviceBytes > 0 && s.rounds == 0);
    shareTwoClauses(g);
    InterfaceTestGpuClause::round(g);
    s = InterfaceTestGpuClause::gpap(g).stats();
    CHECK(made == 1 && s.rounds == 1 && s.sharedClauses == 2 && s.sharedLits == 5);
    LOG(V2_INFO, "testGpapBuildsEngineOnce: ok\n");
}

// The tiny formula (kTinyExpected) as a job's payload.
static const std::vector<int> kTinyPayload = {-1, 2, 0, -1, 3, 0, -2, -3, 0, -4, -5, 6, 0, -6, 7, 0, -6, -7, 0};

// What sharing's export of the interface's post-buffer holds, with `limit` literals of room, sorted.
static std::vector<std::vector<int>> exportedClauses(GpuClauseInterface &g, int limit) {
    std::vector<int> buffer = g.retrieveClauseBufferToShare(limit);
    BufferReader reader = InterfaceTestGpuClause::postBuffer(g).getBufferReader(buffer.data(), buffer.size());
    std::vector<std::vector<int>> clauses;
    for (Mallob::Clause c = reader.getNextIncomingClause(); c.begin; c = reader.getNextIncomingClause()) {
        const int *lits = c.begin;
        clauses.emplace_back(lits, lits + c.size);
    }
    std::sort(clauses.begin(), clauses.end());
    return clauses;
}

// -gpap=1 probes for failed literals: the first round builds the engine and runs the failed-literal
// fixpoint, and the negations of the literals that fail come out as units, once. A later round runs
// nothing while the root gains nothing.
static void testGpapFindsFailedLiterals(mgi::DeferredAPI &api) {
    using Clauses = std::vector<std::vector<int>>;
    AlgoGPAP a(api, true, size_t(256) << 20);
    a.setFormula(std::vector<int>(kTinyPayload));
    const std::vector<int> none, shared = {2, -3, 0, -4, 5, 2, 0};
    a.pushClausesToGpu(mgi::span<const int>(none));
    CHECK(sortedClauses(a.pullResolveFromGPU()) == (Clauses{{-6}, {-1}}));
    AlgoGPAP::Stats s = a.stats();
    CHECK(s.work.probe.units == 2 && s.work.probe.fixpoints == 1 && s.work.probe.fixpointDone);
    CHECK(s.work.probe.fixpointProbes > 0 && s.work.probe.implications > 0);
    CHECK(s.work.probe.fixpointSeconds > 0 && s.work.probe.fixpointCuts == 0);
    a.pushClausesToGpu(mgi::span<const int>(shared));   // no unit among them: the root gains nothing
    CHECK(a.pullResolveFromGPU().empty());
    s = a.stats();
    CHECK(s.rounds == 1 && s.work.probe.units == 2 && s.work.probe.fixpoints == 1 && s.unitsFolded == 0);
    LOG(V2_INFO, "testGpapFindsFailedLiterals: ok\n");
}

// The units GPAP finds reach sharing: the round that found them hands them to the post-buffer, and
// sharing's export of that buffer holds them.
static void testUnitsReachSharing(mgi::DeferredAPI &api) {
    using Clauses = std::vector<std::vector<int>>;
    GpuClauseInterface g(api, gpapParams(true), false);
    g.insertOriginalClauses(kTinyPayload.data(), kTinyPayload.size());
    InterfaceTestGpuClause::round(g);   // the engine and the fixpoint
    CHECK(exportedClauses(g, 1000) == (Clauses{{-6}, {-1}}));
    shareTwoClauses(g);                 // (1 2) (-2 3 4): no unit
    InterfaceTestGpuClause::round(g);
    CHECK(exportedClauses(g, 1000).empty());
    LOG(V2_INFO, "testUnitsReachSharing: ok\n");
}

// 120,000 distinct clauses of 3 literals over 3,009 variables: 1.4 MB of literals.
static std::vector<int> bigPayload() {
    std::vector<int> payload;
    for (int i = 0; i < 120000; i++) {
        payload.insert(payload.end(), {i % 997 + 1, -(998 + i % 1003), 2001 + i % 1009, 0});
    }
    return payload;
}

// The job goes on without GPAP when GPAP cannot start: making the API throws (any exception: MGI's
// kernel loader lets OpenCL's own escape), or the engine does not fit the memory -gpap-mem gives it
// (9 MiB here, 1 MiB after the plug's own buffers, against a 1.4 MB formula; the default fits).
// Either way no later round tries again.
static void testGpapFailsOnce(mgi::DeferredAPI &api) {
    for (bool standard : {true, false}) {
        int asked = 0;
        GpuClauseInterface g([&]() -> mgi::DeferredAPI & {
            asked++;
            if (standard) throw std::runtime_error("no device");
            throw 42;
        }, gpapParams(true), false);
        g.insertOriginalClauses(kPayload.data(), kPayload.size());
        InterfaceTestGpuClause::round(g);
        InterfaceTestGpuClause::round(g);
        const AlgoGPAP::Stats s = InterfaceTestGpuClause::gpap(g).stats();
        CHECK(asked == 1 && s.failed && !s.built && s.rounds == 0);
        CHECK(!InterfaceTestAlgoGPAP::holdsFormula(InterfaceTestGpuClause::gpap(g)));
        shareTwoClauses(g);   // GPAP gave up: what sharing brings is not kept
        CHECK(InterfaceTestGpuClause::input(g).counts().clausesIn == 0);
    }
    const std::vector<int> big = bigPayload();
    for (int memMiB : {9, 2048}) {
        int made = 0;
        GpuClauseInterface g([&]() -> mgi::DeferredAPI & { made++; return api; }, gpapParams(true, memMiB), false);
        g.insertOriginalClauses(big.data(), big.size());
        InterfaceTestGpuClause::round(g);
        InterfaceTestGpuClause::round(g);
        const AlgoGPAP::Stats s = InterfaceTestGpuClause::gpap(g).stats();
        if (memMiB == 9) CHECK(made == 1 && s.failed && !s.built && s.rounds == 0);
        else CHECK(made == 1 && !s.failed && s.built && s.clauses == 120000 && s.rounds == 0);
    }
    LOG(V2_INFO, "testGpapFailsOnce: ok\n");
}

// GPAP's engine on its own (GpapEngine): it builds over the formula's clauses, an empty one left out, and closing
// it frees the engine and the plug while what MGI moved stays readable. A build that does not fit its memory says
// which step failed.
static void testEngineBuildsAndCloses(mgi::DeferredAPI &api) {
    GpapEngine e;
    const char *step = nullptr;
    std::vector<int> formula = {-1, 2, 0, 0, -2, 3, 0, 4, -5, 0};
    CHECK(e.build(api, size_t(256) << 20, std::move(formula), step) == GPAP_OK);
    CHECK(e.open() && e.handle() != nullptr && e.vars() == 5 && e.clauses() == 3 && e.deviceBytes() > 0);
    const MgiGpu::Traffic t = e.traffic();
    CHECK(t.uploads > 0);
    e.close();
    CHECK(!e.open() && e.handle() == nullptr && e.deviceBytes() == 0);
    CHECK(e.traffic().uploads == t.uploads && e.traffic().launches == t.launches);
    GpapEngine small;
    std::vector<int> big = bigPayload();
    CHECK(small.build(api, size_t(9) << 20, std::move(big), step) != GPAP_OK);
    CHECK(std::string(step) == "building the engine" && !small.open());
    LOG(V2_INFO, "testEngineBuildsAndCloses: ok\n");
}

// A job that ends before its first round never makes the API or builds the engine (requestStop).
static void testGpapStopBeforeBuild(mgi::DeferredAPI &api) {
    int made = 0;
    AlgoGPAP a([&]() -> mgi::DeferredAPI & { made++; return api; }, true, size_t(256) << 20);
    a.setFormula(std::vector<int>(kPayload));
    a.requestStop();
    a.pushClausesToGpu(mgi::span<const int>(kPayload));
    CHECK(made == 0 && !a.stats().built && a.stats().rounds == 0);
    LOG(V2_INFO, "testGpapStopBeforeBuild: ok\n");
}

// GpuClauseInterface::stopBackgroundThreads asks the round threads to stop and returns at once, true
// once they are gone: the job polls it, so that its destructor never waits on a GPU step. Idle
// threads just end. A step in flight (here making the API, which takes 1 s) finishes first, and the
// round then builds nothing. The time limits leave room for a busy machine.
static void testInterfaceStopsWithoutWaiting(mgi::DeferredAPI &api) {
    {
        GpuClauseInterface g(api, gpapParams(true), true);
        usleep(20 * 1000);   // the threads are in their first round or the pause after it
        const float t0 = Timer::elapsedSeconds();
        while (!g.stopBackgroundThreads()) usleep(1000);
        CHECK(Timer::elapsedSeconds() - t0 < 5);
    }
    {
        std::atomic_int made{0};
        GpuClauseInterface g([&]() -> mgi::DeferredAPI & {
            made++;
            usleep(1000 * 1000);
            return api;
        }, gpapParams(true), true);
        g.insertOriginalClauses(kPayload.data(), kPayload.size());
        while (made == 0) usleep(1000);   // the round thread is making the API (its next round)
        const float t0 = Timer::elapsedSeconds();
        CHECK(!g.stopBackgroundThreads() && Timer::elapsedSeconds() - t0 < 0.5);   // it does not wait
        while (!g.stopBackgroundThreads()) usleep(1000);
        CHECK(Timer::elapsedSeconds() - t0 < 5 && made == 1 && !InterfaceTestGpuClause::gpap(g).stats().built);
    }
    LOG(V2_INFO, "testInterfaceStopsWithoutWaiting: ok\n");
}

// Clauses from sharing reach the GPU's input as clauses, each ended with a 0 (a sharing buffer holds
// them back to back), and a round takes what came since the last round, once.
static void testSharedClausesReachTheRoundInput(mgi::DeferredAPI &api) {
    using Clauses = std::vector<std::vector<int>>;
    GpuClauseInterface g(api, gpapParams(true), false);
    g.insertOriginalClauses(kPayload.data(), kPayload.size());
    InterfaceTestGpuClause::round(g);   // builds the engine
    shareThreeClauses(g);
    CHECK(InterfaceTestGpuClause::input(g).waitingLits() == 7);
    CHECK(sortedClauses(InterfaceTestGpuClause::input(g).take()) == (Clauses{{-3, 4, 5}, {-2, 3}, {1, 2}}));
    shareThreeClauses(g);
    InterfaceTestGpuClause::round(g);   // takes what came since the last round, once
    InterfaceTestGpuClause::round(g);
    const AlgoGPAP::Stats s = InterfaceTestGpuClause::gpap(g).stats();
    CHECK(s.sharedClauses == 3 && s.sharedLits == 7);
    const GpapRoundInput::Counts c = InterfaceTestGpuClause::input(g).counts();
    CHECK(c.clausesIn == 6 && c.clausesTaken == 6 && c.clausesDropped == 0);
    LOG(V2_INFO, "testSharedClausesReachTheRoundInput: ok\n");
}

// The GPU's thread runs rounds back to back: once the engine is up, what sharing brings is taken within
// milliseconds, not after a pause.
static void testGpapRoundsRunBackToBack(mgi::DeferredAPI &api) {
    GpuClauseInterface g(api, gpapParams(true), true);   // with its round thread
    g.insertOriginalClauses(kPayload.data(), kPayload.size());
    const auto takenAfterSharing = [&]() {
        const int64_t before = InterfaceTestGpuClause::input(g).counts().clausesTaken;
        const float t0 = Timer::elapsedSeconds();
        shareThreeClauses(g);
        while (InterfaceTestGpuClause::input(g).counts().clausesTaken < before + 3 && Timer::elapsedSeconds() - t0 < 10)
            usleep(1000);
        return Timer::elapsedSeconds() - t0;
    };
    takenAfterSharing();   // taken at once by the first round, which then makes the API and builds the engine
    takenAfterSharing();   // taken once the engine is up
    float worst = 0;
    for (int i = 0; i < 5; i++) {
        usleep(50 * 1000);
        worst = std::max(worst, takenAfterSharing());
    }
    CHECK(worst < 0.3);
    LOG(V2_INFO, "testGpapRoundsRunBackToBack: ok (taken within %.3f s)\n", worst);
}

// A suspended job's GPAP rests (ForkedSatJob::appl_suspend): no round takes clauses or builds the engine, and what
// sharing brings waits. Once the job goes on, so do the rounds.
static void testRoundsRestWhileTheJobIsSuspended(mgi::DeferredAPI &api) {
    std::atomic_int made{0};
    GpuClauseInterface g([&]() -> mgi::DeferredAPI & { made++; return api; }, gpapParams(true), true);
    GpapRoundInput &input = InterfaceTestGpuClause::input(g);
    const auto allTaken = [&]() {
        const float t0 = Timer::elapsedSeconds();
        while (input.waitingLits() > 0 && Timer::elapsedSeconds() - t0 < 10) usleep(1000);
        return input.waitingLits() == 0;
    };
    g.setSuspended(true);
    usleep(50 * 1000);   // a round under way ends
    g.insertOriginalClauses(kPayload.data(), kPayload.size());
    shareThreeClauses(g);
    usleep(300 * 1000);  // 30 times the thread's pause
    CHECK(made == 0 && input.waitingLits() == 7);
    g.setSuspended(false);
    CHECK(allTaken());
    shareThreeClauses(g);   // taken once the engine is up
    CHECK(allTaken() && made == 1);
    g.setSuspended(true);
    usleep(300 * 1000);
    shareThreeClauses(g);
    usleep(300 * 1000);
    CHECK(input.waitingLits() == 7);
    LOG(V2_INFO, "testRoundsRestWhileTheJobIsSuspended: ok\n");
}

// -gpap-input-lits: the shared clauses that wait for the GPU at most; past it a broadcast loses its longest.
static void testRoundInputCapIsAnOption(mgi::DeferredAPI &api) {
    GpuClauseInterface g(api, gpapParams(true, 256, 3), false);
    shareThreeClauses(g);   // (1 2) (-2 3) (-3 4 5): 7 literals, 3 fit
    const GpapRoundInput::Counts c = InterfaceTestGpuClause::input(g).counts();
    CHECK(c.clausesIn == 3 && c.clausesDropped == 2 && c.litsDropped == 5);
    CHECK(InterfaceTestGpuClause::input(g).take() == (std::vector<int>{1, 2, 0}));
    LOG(V2_INFO, "testRoundInputCapIsAnOption: ok\n");
}

// A round folds the shared units the engine's root does not hold into it, and the fixpoint runs again
// after. In (-1 -2 3) (-1 -2 -3) no literal fails until 1 is set; then 2 does, and (-2) comes out. Units
// the root already holds, here 1 and GPAP's own (-2) back from sharing, run nothing.
static void testFixpointRunsAgainWhenTheRootGains(mgi::DeferredAPI &api) {
    using Clauses = std::vector<std::vector<int>>;
    const std::vector<int> formula = {-1, -2, 3, 0, -1, -2, -3, 0}, unit = {1, 0}, again = {1, 0, -2, 0, 2, 3, 0};
    GpuClauseInterface g(api, gpapParams(true), false);
    g.insertOriginalClauses(formula.data(), formula.size());
    InterfaceTestGpuClause::round(g);
    AlgoGPAP::Stats s = InterfaceTestGpuClause::gpap(g).stats();
    CHECK(s.built && s.work.probe.fixpoints == 1 && s.work.probe.units == 0);
    g.insertClausesFromSharing(unit.data(), unit.size());
    InterfaceTestGpuClause::round(g);
    s = InterfaceTestGpuClause::gpap(g).stats();
    CHECK(s.work.probe.fixpoints == 2 && s.work.probe.units == 1 && s.unitsFolded == 1);
    g.insertClausesFromSharing(again.data(), again.size());
    InterfaceTestGpuClause::round(g);
    s = InterfaceTestGpuClause::gpap(g).stats();
    CHECK(s.work.probe.fixpoints == 2 && s.work.probe.units == 1 && s.unitsFolded == 1);
    CHECK(exportedClauses(g, 1000) == (Clauses{{-2}}));
    LOG(V2_INFO, "testFixpointRunsAgainWhenTheRootGains: ok\n");
}

// The first round, which builds the engine, already knows the formula's root: in (1) (-1 2) (3 4 5) the root
// holds 1 and 2, so of the shared units 2 and 3 only 3 is folded.
static void testFirstRoundFoldsOnlyUnitsTheFormulaLeavesFree(mgi::DeferredAPI &api) {
    const std::vector<int> formula = {1, 0, -1, 2, 0, 3, 4, 5, 0}, shared = {2, 0, 3, 0};
    AlgoGPAP a(api, true, size_t(256) << 20);
    a.setFormula(std::vector<int>(formula));
    a.pushClausesToGpu(mgi::span<const int>(shared));
    const AlgoGPAP::Stats s = a.stats();
    CHECK(s.built && !s.failed && s.unitsFolded == 1);
    LOG(V2_INFO, "testFirstRoundFoldsOnlyUnitsTheFormulaLeavesFree: ok\n");
}

// A shared unit whose negation the root holds is folded: its conflict shows the formula unsatisfiable. After
// that nothing more is folded or costs GPU work. In (-1 -2 3) (-1 -2 -3), 1 makes the fixpoint find (-2), and
// then the shared unit 2 conflicts.
static void testAUnitAgainstTheRootEndsTheFolding(mgi::DeferredAPI &api) {
    const std::vector<int> formula = {-1, -2, 3, 0, -1, -2, -3, 0}, none, one = {1, 0}, two = {2, 0}, three = {3, 0};
    AlgoGPAP a(api, true, size_t(256) << 20);
    a.setFormula(std::vector<int>(formula));
    a.pushClausesToGpu(mgi::span<const int>(none));   // the engine and the fixpoint
    a.pushClausesToGpu(mgi::span<const int>(one));
    CHECK(a.stats().work.probe.units == 1 && !InterfaceTestAlgoGPAP::unsat(a));
    a.pushClausesToGpu(mgi::span<const int>(two));
    CHECK(a.stats().unitsFolded == 2 && !a.stats().failed && InterfaceTestAlgoGPAP::unsat(a));
    const int64_t launches = a.traffic().launches;
    a.pushClausesToGpu(mgi::span<const int>(three));
    CHECK(a.stats().unitsFolded == 2 && a.traffic().launches == launches);
    LOG(V2_INFO, "testAUnitAgainstTheRootEndsTheFolding: ok\n");
}

// Only new units are folded, each once: a unit shared twice in one round goes in once, and a round whose
// units the root already holds folds and counts none and costs no GPU work. In (-1 -2 3) (-1 -2 -3), the
// unit 1 makes the fixpoint find (-2).
static void testOnlyNewSharedUnitsAreFolded(mgi::DeferredAPI &api) {
    const std::vector<int> formula = {-1, -2, 3, 0, -1, -2, -3, 0}, twice = {1, 0, 1, 0}, held = {1, 0, -2, 0};
    GpuClauseInterface g(api, gpapParams(true), false);
    g.insertOriginalClauses(formula.data(), formula.size());
    InterfaceTestGpuClause::round(g);   // the engine and the fixpoint
    g.insertClausesFromSharing(twice.data(), twice.size());
    InterfaceTestGpuClause::round(g);
    AlgoGPAP::Stats s = InterfaceTestGpuClause::gpap(g).stats();
    CHECK(s.unitsFolded == 1 && s.work.probe.fixpoints == 2 && s.work.probe.units == 1);
    const int64_t launches = InterfaceTestGpuClause::gpap(g).traffic().launches;
    g.insertClausesFromSharing(held.data(), held.size());
    InterfaceTestGpuClause::round(g);
    s = InterfaceTestGpuClause::gpap(g).stats();
    CHECK(s.unitsFolded == 1 && s.work.probe.fixpoints == 2 && s.rounds == 2);
    CHECK(InterfaceTestGpuClause::gpap(g).traffic().launches == launches);
    LOG(V2_INFO, "testOnlyNewSharedUnitsAreFolded: ok\n");
}

// A shared unit over a variable the formula does not have (sharing also brings clauses of later revisions) is
// left out: GPAP would refuse the whole fold. In (-1 -2 3) (-1 -2 -3), of the units 4, -5 and 1 only 1 is
// folded, and the fixpoint runs again once and finds (-2).
static void testSharedUnitsOverOtherVariablesAreLeftOut(mgi::DeferredAPI &api) {
    const std::vector<int> formula = {-1, -2, 3, 0, -1, -2, -3, 0}, none, shared = {4, 0, -5, 0, 1, 0};
    AlgoGPAP a(api, true, size_t(256) << 20);
    a.setFormula(std::vector<int>(formula));
    a.pushClausesToGpu(mgi::span<const int>(none));
    a.pushClausesToGpu(mgi::span<const int>(shared));
    const AlgoGPAP::Stats s = a.stats();
    CHECK(!s.failed && s.unitsFolded == 1 && s.work.probe.fixpoints == 2 && s.work.probe.units == 1);
    LOG(V2_INFO, "testSharedUnitsOverOtherVariablesAreLeftOut: ok\n");
}

// -gpap-probe-seconds reaches failed-literal probing: 10 s a call unless the option says otherwise.
static void testProbeSecondsIsAnOption(mgi::DeferredAPI &api) {
    Parameters p = gpapParams(true);
    {
        GpuClauseInterface g(api, p, false);
        CHECK(InterfaceTestAlgoGPAP::probeOptions(InterfaceTestGpuClause::gpap(g)).seconds == 10);
    }
    p.gpapProbeSeconds.set(2);
    GpuClauseInterface g(api, p, false);
    CHECK(InterfaceTestAlgoGPAP::probeOptions(InterfaceTestGpuClause::gpap(g)).seconds == 2);
    LOG(V2_INFO, "testProbeSecondsIsAnOption: ok\n");
}

// A failed-literal fixpoint that its budget cut goes on in the next rounds while each cut call still finds a
// unit, and stops after one that finds none (here a budget of 4 probes a call stands in for the seconds). In
// (-i a_i) (-i -a_i), i = 1..6, each literal i fails. With the default budget, or none (0 s), one call finds
// all six.
static void testFixpointGoesOnAfterACut(mgi::DeferredAPI &api) {
    std::vector<int> formula;
    for (int i = 1; i <= 6; i++) formula.insert(formula.end(), {-i, 6 + i, 0, -i, -(6 + i), 0});
    const std::vector<int> none;
    {
        GpapOptions o;
        o.probe.probes = 4;
        AlgoGPAP a(api, true, size_t(256) << 20, o);
        a.setFormula(std::vector<int>(formula));
        int64_t units = 0, calls = 0;
        int idle = 0;   // rounds in a row without a fixpoint call
        for (int r = 0; r < 12; r++) {
            a.pushClausesToGpu(mgi::span<const int>(none));
            const GpapProbe::Stats p = a.stats().work.probe;
            CHECK(p.units >= units && p.fixpoints >= calls);
            idle = p.fixpoints == calls ? idle + 1 : 0;
            units = p.units;
            calls = p.fixpoints;
        }
        const GpapProbe::Stats p = a.stats().work.probe;
        CHECK(p.units == 6 && p.fixpoints > 1 && p.fixpointCuts == p.fixpoints && !p.fixpointDone && idle >= 2);
    }
    for (double seconds : {10.0, 0.0}) {
        GpapOptions o;
        o.probe.seconds = seconds;
        AlgoGPAP whole(api, true, size_t(256) << 20, o);
        whole.setFormula(std::vector<int>(formula));
        whole.pushClausesToGpu(mgi::span<const int>(none));
        whole.pushClausesToGpu(mgi::span<const int>(none));
        const GpapProbe::Stats p = whole.stats().work.probe;
        CHECK(p.units == 6 && p.fixpoints == 1 && p.fixpointCuts == 0 && p.fixpointDone);
    }
    LOG(V2_INFO, "testFixpointGoesOnAfterACut: ok\n");
}

// A fixpoint call that ends because the units it folded conflict (the formula is unsatisfiable) was not cut by
// its budget. In (1 2) (1 -2) (-1 3) (-1 -3), -1 fails, and the unit 1 then sets 3 against (-1 -3).
static void testAnUnsatFixpointIsNotACut(mgi::DeferredAPI &api) {
    const std::vector<int> formula = {1, 2, 0, 1, -2, 0, -1, 3, 0, -1, -3, 0}, none;
    AlgoGPAP a(api, true, size_t(256) << 20);
    a.setFormula(std::vector<int>(formula));
    for (int r = 0; r < 3; r++) a.pushClausesToGpu(mgi::span<const int>(none));
    const GpapProbe::Stats p = a.stats().work.probe;
    CHECK(p.fixpoints == 1 && p.fixpointCuts == 0);
    LOG(V2_INFO, "testAnUnsatFixpointIsNotACut: ok\n");
}

// A step of a round that fails (folding the shared units, say) closes GPAP for the job, and the round's
// strategies then do nothing: they must not reach the engine and the plug that closing freed. What MGI moved
// stays readable.
static void testRoundStopsAfterAFailedStep(mgi::DeferredAPI &api) {
    AlgoGPAP a(api, true, size_t(256) << 20);
    a.setFormula(std::vector<int>(kTinyPayload));
    const std::vector<int> none;
    a.pushClausesToGpu(mgi::span<const int>(none));   // the engine and the fixpoint
    int64_t folded = 0;
    const char *step = nullptr;
    const std::vector<int> four = {4, 0};
    CHECK(InterfaceTestAlgoGPAP::engine(a).feed(mgi::span<const int>(four), &folded, step) == GPAP_OK && folded == 1);
    const int64_t launches = a.traffic().launches;   // the root gained 4: probing is due again
    CHECK(launches > 0);
    InterfaceTestAlgoGPAP::failThenRound(a);
    const AlgoGPAP::Stats s = a.stats();
    CHECK(s.failed && s.work.probe.fixpoints == 1 && a.traffic().launches == launches);
    LOG(V2_INFO, "testRoundStopsAfterAFailedStep: ok\n");
}

// The engine's version moves whenever the engine grows stronger: a feed that folds a unit the root does not hold,
// and a root read that finds more literals set than the last one. A feed of held units, or a read that finds the
// same root, leaves it. In (-1 2) (-2 3) (4 5) the root starts empty, and 1 sets 2 and 3.
static void testEngineVersionMoves(mgi::DeferredAPI &api) {
    GpapEngine e;
    const char *step = nullptr;
    CHECK(e.build(api, size_t(256) << 20, std::vector<int>{-1, 2, 0, -2, 3, 0, 4, 5, 0}, step) == GPAP_OK);
    const int64_t v0 = e.version();
    CHECK(e.rootSet() == 0);
    int64_t folded = 0;
    const std::vector<int> one = {1, 0};
    CHECK(e.feed(mgi::span<const int>(one), &folded, step) == GPAP_OK && folded == 1 && e.version() == v0 + 1);
    CHECK(e.readRoot() == GPAP_OK && e.rootSet() == 3 && e.version() == v0 + 2);
    CHECK(e.readRoot() == GPAP_OK && e.version() == v0 + 2);
    CHECK(e.feed(mgi::span<const int>(one), &folded, step) == GPAP_OK && folded == 0 && e.version() == v0 + 2);
    LOG(V2_INFO, "testEngineVersionMoves: ok\n");
}

// A round runs the strategies of its work in their order, each one that is due, and none once GPAP closed. It
// stops after one that fails or throws (GPAP then fails for the job), finds the root in conflict, or sees the job
// stop: no strategy after it runs, in that round or later.
static void testRoundRunsTheStrategiesInOrder(mgi::DeferredAPI &api) {
    using Runs = std::vector<std::string>;
    const std::vector<int> none;
    {
        Runs runs;
        AlgoGPAP a(api, true, size_t(256) << 20);
        a.setFormula(std::vector<int>(kTinyPayload));
        std::vector<std::unique_ptr<GpapStrategy>> work;
        work.push_back(std::make_unique<TestStrategy>("a", runs));
        work.push_back(std::make_unique<TestStrategy>("b", runs, false));
        work.push_back(std::make_unique<TestStrategy>("c", runs));
        const TestStrategy *first = static_cast<const TestStrategy *>(work.front().get());
        InterfaceTestAlgoGPAP::useStrategies(a, std::move(work));
        a.pushClausesToGpu(mgi::span<const int>(none));
        a.pushClausesToGpu(mgi::span<const int>(none));
        CHECK(runs == (Runs{"a", "c", "a", "c"}) && !a.stats().failed && first->sharedSeen == 0);
        const std::vector<int> shared = {2, -3, 0};
        a.pushClausesToGpu(mgi::span<const int>(shared));
        CHECK(runs.size() == 6 && first->sharedSeen == 3);
        InterfaceTestAlgoGPAP::failThenRound(a);
        CHECK(runs.size() == 6 && a.stats().failed);
    }
    for (TestStrategy::Act act : {TestStrategy::kFail, TestStrategy::kThrow, TestStrategy::kUnsat, TestStrategy::kStop}) {
        Runs runs;
        AlgoGPAP a(api, true, size_t(256) << 20);
        a.setFormula(std::vector<int>(kTinyPayload));
        std::vector<std::unique_ptr<GpapStrategy>> work;
        work.push_back(std::make_unique<TestStrategy>("first", runs, true, act, &a));
        work.push_back(std::make_unique<TestStrategy>("second", runs));
        InterfaceTestAlgoGPAP::useStrategies(a, std::move(work));
        a.pushClausesToGpu(mgi::span<const int>(none));
        a.pushClausesToGpu(mgi::span<const int>(none));
        const bool fails = act == TestStrategy::kFail || act == TestStrategy::kThrow;
        CHECK(runs == (Runs{"first"}) && a.stats().failed == fails);
    }
    LOG(V2_INFO, "testRoundRunsTheStrategiesInOrder: ok\n");
}

// -gpap-work names the strategies a round runs, in order, comma-separated: each one GPAP knows, none twice, no
// empty name; an empty list names none, and GpapOptions{} names probe, as the option does. Every name GPAP knows
// makes its strategy.
static void testGpapWorkNames(mgi::DeferredAPI &api) {
    using Names = std::vector<std::string>;
    Names names;
    std::string why;
    CHECK(gpapWorkNames("probe", &names, &why) && names == (Names{"probe"}));
    CHECK(gpapWorkNames("", &names, &why) && names.empty());
    CHECK(gpapWorkNames("probe", nullptr, &why));   // as the option checker asks: only whether it is one
    const std::vector<std::pair<const char *, const char *>> bad = {
        {"vivify", "vivify"}, {"probe,probe", "twice"}, {"probe,", "empty"}, {",probe", "empty"}, {" probe", " probe"}};
    for (const auto &[list, said] : bad) {
        why.clear();
        CHECK(!gpapWorkNames(list, &names, &why) && why.find(said) != std::string::npos);
    }
    CHECK(GpapOptions().work == "probe" && !gpapStrategyNames().empty());
    for (const std::string &name : gpapStrategyNames()) {
        GpapOptions o;
        o.work = name;
        AlgoGPAP a(api, true, size_t(256) << 20, o);
        CHECK(!a.stats().failed && InterfaceTestAlgoGPAP::strategyNames(a) == (Names{name}));
    }
    LOG(V2_INFO, "testGpapWorkNames: ok\n");
}

// A -gpap-work list that is not one (mallob's option checkers refuse it before any job starts) ends GPAP for a job
// that gets it anyway: GPAP fails at once, keeps no copy of the formula, and makes no API. With GPAP off, the list
// is not read.
static void testABadWorkListEndsGpap(mgi::DeferredAPI &api) {
    GpapOptions o;
    o.work = "probe,vivify";
    int made = 0;
    AlgoGPAP a([&]() -> mgi::DeferredAPI & { made++; return api; }, true, size_t(256) << 20, o);
    CHECK(a.stats().failed && !a.takesClauses());
    a.setFormula(std::vector<int>(kTinyPayload));
    CHECK(!InterfaceTestAlgoGPAP::holdsFormula(a));
    const std::vector<int> none;
    a.pushClausesToGpu(mgi::span<const int>(none));
    CHECK(a.stats().failed && !a.stats().built && !a.takesClauses() && made == 0);
    AlgoGPAP off(api, false, size_t(256) << 20, o);
    CHECK(!off.stats().failed);
    LOG(V2_INFO, "testABadWorkListEndsGpap: ok\n");
}

// -gpap-work= (empty) is the control: the engine is built and fed the shared units its root does not hold, and
// nothing is searched or goes to sharing. With no strategy reading the root, a feed reads it after one that folded
// units: in (-1 2) (-2 3) (4 5), once 1 is in, 2, 3 and 1 again are held, and only 1 is folded.
static void testEmptyWorkIsTheControl(mgi::DeferredAPI &api) {
    const std::vector<int> formula = {-1, 2, 0, -2, 3, 0, 4, 5, 0}, one = {1, 0}, held = {2, 0, 3, 0, 1, 0};
    Parameters p = gpapParams(true);
    p.gpapWork.set("");
    GpuClauseInterface g(api, p, false);
    g.insertOriginalClauses(formula.data(), formula.size());
    InterfaceTestGpuClause::round(g);
    g.insertClausesFromSharing(one.data(), one.size());
    InterfaceTestGpuClause::round(g);
    g.insertClausesFromSharing(held.data(), held.size());
    InterfaceTestGpuClause::round(g);
    const AlgoGPAP::Stats s = InterfaceTestGpuClause::gpap(g).stats();
    CHECK(InterfaceTestAlgoGPAP::strategyNames(InterfaceTestGpuClause::gpap(g)).empty());
    CHECK(s.built && !s.failed && s.rounds == 2 && s.unitsFolded == 1);
    CHECK(s.work.probe.fixpoints == 0 && s.work.probe.units == 0 && exportedClauses(g, 1000).empty());
    LOG(V2_INFO, "testEmptyWorkIsTheControl: ok\n");
}

// GPAP's found box keeps each clause once, whatever the order of its literals, and hands over what came since
// the last take, each clause's literals ascending.
static void testFoundKeepsEachClauseOnce() {
    GpapFound f;
    const int unit = -6, ab[] = {3, -2}, ba[] = {-2, 3};
    CHECK(f.add(&unit, 1) && f.add(ab, 2) && !f.add(&unit, 1) && !f.add(ba, 2));
    CHECK(f.take() == (std::vector<int>{-6, 0, -2, 3, 0}) && f.take().empty());
    CHECK(!f.add(ba, 2));   // found before the last take: still found
    LOG(V2_INFO, "testFoundKeepsEachClauseOnce: ok\n");
}

// The interface tells its publisher about each of sharing's exports: clauses that the full post-buffer
// refused are not offered again before sharing's next export, and are taken after it.
static void testRefusedClausesWaitForSharingsNextExport(mgi::DeferredAPI &api) {
    GpuClauseInterface g(api, gpapParams(true), false);
    const GpapPublisher &pub = InterfaceTestGpuClause::publisher(g);
    const auto binaries = [](int from, int n) {
        std::vector<int> c;
        for (int i = from; i < from + n; i++) c.insert(c.end(), {i, i + 1, 0});
        return c;
    };
    InterfaceTestGpuClause::publish(g, binaries(1, 600000));   // past the post-buffer's 1M literals
    g.retrieveClauseBufferToShare(1000);   // this export makes it refuse, once its storage is full
    for (int from = 600001, i = 0; i < 40 && pub.refusals() == 0; from += 50000, i++)
        InterfaceTestGpuClause::publish(g, binaries(from, 50000));
    const long accepted = pub.accepted(), refusals = pub.refusals();
    CHECK(refusals > 0);
    for (int i = 0; i < 10; i++) InterfaceTestGpuClause::publish(g, {});
    CHECK(pub.accepted() == accepted && pub.refusals() == refusals);
    g.retrieveClauseBufferToShare(1000);
    InterfaceTestGpuClause::publish(g, {});
    CHECK(pub.accepted() > accepted);
    LOG(V2_INFO, "testRefusedClausesWaitForSharingsNextExport: ok (%ld refusals, then %ld taken)\n", refusals,
        pub.accepted() - accepted);
}

// While sharing exports from another thread, which makes the post-buffer refuse clauses at times, every
// clause handed to the interface's publisher reaches sharing once: refused ones are offered again, none is
// lost and none comes twice.
static void testPublishingLosesNothingUnderExports(mgi::DeferredAPI &api) {
    GpuClauseInterface g(api, gpapParams(true), false);
    const GpapPublisher &pub = InterfaceTestGpuClause::publisher(g);
    std::atomic_bool done{false};
    std::vector<std::vector<int>> exported;
    const auto exportOnce = [&]() {
        for (auto &c : exportedClauses(g, 1 << 20)) exported.push_back(std::move(c));
    };
    std::thread exporter([&]() { while (!done) exportOnce(); });
    const int kBatches = 200, kPerBatch = 500;   // 100,000 distinct clauses of two literals
    for (int b = 0; b < kBatches; b++) {
        std::vector<int> found;
        for (int i = 0; i < kPerBatch; i++) found.insert(found.end(), {b * kPerBatch + i + 1, b * kPerBatch + i + 2, 0});
        InterfaceTestGpuClause::publish(g, std::move(found));
    }
    done = true;
    exporter.join();
    for (int i = 0; i < 3 && pub.waitingInts() > 0; i++) {   // the refused ones, offered again after an export
        exportOnce();
        InterfaceTestGpuClause::publish(g, {});
    }
    exportOnce();
    std::sort(exported.begin(), exported.end());
    CHECK(std::adjacent_find(exported.begin(), exported.end()) == exported.end());
    CHECK(pub.dropped() == 0 && pub.waitingInts() == 0);
    CHECK((long)exported.size() == (long)kBatches * kPerBatch && pub.accepted() == (long)exported.size());
    LOG(V2_INFO, "testPublishingLosesNothingUnderExports: ok (%zu clauses, %ld refusals)\n", exported.size(),
        pub.refusals());
}

// The counts behind the layer's summary lines: what came in, was taken and dropped at the input; what
// GPAP found; what went to sharing and what sharing exported; the rounds' time, rows and traffic.
static void testLayerCountsWhatGoesInAndOut(mgi::DeferredAPI &api) {
    GpuClauseInterface g(api, gpapParams(true, 256, 5), false);   // at most 5 literals wait
    g.insertOriginalClauses(kTinyPayload.data(), kTinyPayload.size());
    InterfaceTestGpuClause::round(g);   // the engine; the fixpoint finds -6 and -1
    shareThreeClauses(g);               // 7 literals: the oldest 2-literal clause is dropped
    InterfaceTestGpuClause::round(g);
    std::vector<int> buffer = g.retrieveClauseBufferToShare(1000);
    const GpuClauseInterface::GpapTotals t = g.gpapTotals();
    CHECK(t.input.clausesIn == 3 && t.input.clausesDropped == 1 && t.input.clausesTaken == 2);
    CHECK(t.gpap.rounds == 1 && t.gpap.work.probe.units == 2 && t.gpap.work.probe.fixpoints == 1);
    CHECK(t.toSharing == 2 && t.refused == 0 && t.dropped == 0 && t.exported == 2);
    CHECK(t.roundSeconds > 0 && t.roundCpuSeconds > 0 && t.rows > 0 && t.traffic.launches > 0);
    LOG(V2_INFO, "testLayerCountsWhatGoesInAndOut: ok\n");
}

// A summary line covers a span in which the rounds did something. Rounds that wait for clauses, or run
// after GPAP gave up, get none, so the log does not fill with zeros every 10 s.
static void testSummaryOnlyWhenTheRoundsDidSomething(mgi::DeferredAPI &api) {
    using Totals = GpuClauseInterface::GpapTotals;
    GpuClauseInterface g(api, gpapParams(true), false);
    g.insertOriginalClauses(kTinyPayload.data(), kTinyPayload.size());
    const Totals start = g.gpapTotals();
    InterfaceTestGpuClause::round(g);   // the engine; the fixpoint finds -6 and -1
    const Totals built = g.gpapTotals();
    CHECK(InterfaceTestGpuClause::summaryDue(start, built));
    InterfaceTestGpuClause::round(g);   // nothing came
    const Totals idle = g.gpapTotals();
    CHECK(!InterfaceTestGpuClause::summaryDue(built, idle));
    shareTwoClauses(g);
    InterfaceTestGpuClause::round(g);
    const Totals took = g.gpapTotals();
    CHECK(InterfaceTestGpuClause::summaryDue(idle, took));
    InterfaceTestAlgoGPAP::failThenRound(InterfaceTestGpuClause::gpap(g));   // GPAP gives up
    CHECK(InterfaceTestGpuClause::gpap(g).rows() == 0);
    shareTwoClauses(g);
    InterfaceTestGpuClause::round(g);
    CHECK(!InterfaceTestGpuClause::summaryDue(took, g.gpapTotals()));
    LOG(V2_INFO, "testSummaryOnlyWhenTheRoundsDidSomething: ok\n");
}

// Sharing's merge reads the GPU's clauses in place, so they must outlive it (freed memory holds junk in
// this binary). Both of sharing's merges: the default and the priority-based one (-pbbm).
static void testSharingMergesGpuClauses(mgi::DeferredAPI &api, bool priorityBased) {
    using Clauses = std::vector<std::vector<int>>;
    Parameters params = gpapParams(true);
    params.priorityBasedBufferMerging.set(priorityBased);
    GpuClauseInterface g(api, params, false);
    // Clauses from the GPU, of three lengths, as its result thread adds them.
    Clauses fromGpu = {{-6}, {-1}, {7}, {2, -3}, {4, 5}, {-9, 8, 10}};
    for (std::vector<int> &c : fromGpu)
        CHECK(InterfaceTestGpuClause::postBuffer(g).addClause(Mallob::Clause(c.data(), (int)c.size(), std::min((int)c.size(), 2))));
    QuietActor actor(params);
    JobTreeSnapshot root{};             // the root, without children
    root.leftChildNodeRank = root.rightChildNodeRank = root.parentNodeRank = -1;
    // Never destroyed: its destructor sends to the job tree's parent, and there is no job tree here.
    auto *session = new ClauseSharingSession(params, &actor, root, nullptr, 0, 1.0f);
    session->setGpuClauseSource(&g);
    std::list<std::vector<int>> elems;
    elems.push_back(InplaceClauseAggregation::neutralElem());   // the job tree's: no clauses
    std::vector<int> merged = InterfaceTestSharingSession::merge(*session, elems);
    InplaceClauseAggregation(merged).stripToRawBuffer();
    StaticClauseStore<false> store(params, false, 256, true, INT32_MAX);
    BufferReader reader = store.getBufferReader(merged.data(), merged.size());
    Clauses shared;
    for (Mallob::Clause c = reader.getNextIncomingClause(); c.begin; c = reader.getNextIncomingClause()) {
        const int *lits = c.begin;
        shared.emplace_back(lits, lits + c.size);
        std::sort(shared.back().begin(), shared.back().end());
    }
    for (std::vector<int> &c : fromGpu) std::sort(c.begin(), c.end());
    std::sort(shared.begin(), shared.end());
    std::sort(fromGpu.begin(), fromGpu.end());
    CHECK(shared == fromGpu);
    LOG(V2_INFO, "testSharingMergesGpuClauses(%s): ok\n", priorityBased ? "priority-based" : "default");
}

// Jobs of one process (the preprocessing actors of -mono-app=SATWITHPRE) build their engines at the
// same time, each on its own MGI API: every build succeeds.
static void testGpapBuildsConcurrently() {
    const int n = 4;
    const std::vector<int> big = bigPayload();
    std::vector<std::unique_ptr<GpuClauseInterface>> gs;
    for (int i = 0; i < n; i++) {
        gs.emplace_back(new GpuClauseInterface(GpuApiSource::Make(), gpapParams(true), false));
        gs.back()->insertOriginalClauses(big.data(), big.size());
    }
    std::vector<std::thread> threads;
    for (auto &g : gs) threads.emplace_back([&g]() { InterfaceTestGpuClause::round(*g); });
    for (auto &t : threads) t.join();
    for (auto &g : gs) CHECK(InterfaceTestGpuClause::gpap(*g).stats().built);
    threads.clear();
    for (auto &g : gs) threads.emplace_back([&g]() { g.reset(); });   // freed at once, as jobs end
    for (auto &t : threads) t.join();
    LOG(V2_INFO, "testGpapBuildsConcurrently: ok\n");
}

// The engine keeps what it needs of the formula, so once it is built AlgoGPAP holds no copy, and a
// formula handed over again (a solver restart hands it over again) is not kept either.
static void testGpapKeepsNoFormulaCopy(mgi::DeferredAPI &api) {
    int made = 0;
    AlgoGPAP a([&]() -> mgi::DeferredAPI & { made++; return api; }, true, size_t(256) << 20);
    const std::vector<int> none;
    a.setFormula(std::vector<int>(kPayload));
    a.pushClausesToGpu(mgi::span<const int>(none));
    CHECK(a.stats().built && !InterfaceTestAlgoGPAP::holdsFormula(a));
    a.setFormula(std::vector<int>(kPayload));
    a.pushClausesToGpu(mgi::span<const int>(none));
    CHECK(made == 1 && a.stats().clauses == 3 && !InterfaceTestAlgoGPAP::holdsFormula(a));
    LOG(V2_INFO, "testGpapKeepsNoFormulaCopy: ok\n");
}

// A GPAP build's job hooks its GPU interface into sharing only with -gpap=1: with -gpap=0 sharing runs
// as in a build without a GPU (ForkedSatJob). The interface's hook replaces the cross-job sharing's.
static void testInterfaceInUseOnlyWithGpap(mgi::DeferredAPI &api) {
    GpuClauseInterface off(api, gpapParams(false), false), on(api, gpapParams(true), false);
    CHECK(!off.inUse() && on.inUse());
    CHECK(!Parameters().gpap());   // off unless asked for
    LOG(V2_INFO, "testInterfaceInUseOnlyWithGpap: ok\n");
}

// Under proof production or on-the-fly checking GPAP does nothing: clauses carry IDs then, and the ones it finds
// would have none. It makes no API and keeps neither the formula nor shared clauses. The last test: the IDs, once
// on, stay on for the process.
static void testNothingRunsWhenClausesCarryIds(mgi::DeferredAPI &api) {
    ClauseMetadata::enableClauseIds();
    int made = 0;
    GpuClauseInterface g([&]() -> mgi::DeferredAPI & { made++; return api; }, gpapParams(true), false);
    g.insertOriginalClauses(kTinyPayload.data(), kTinyPayload.size());
    AlgoGPAP &a = InterfaceTestGpuClause::gpap(g);
    CHECK(!a.takesClauses() && !InterfaceTestAlgoGPAP::holdsFormula(a));
    InterfaceTestGpuClause::round(g);
    CHECK(made == 0 && !a.stats().built && !a.stats().failed && a.pullResolveFromGPU().empty());
    LOG(V2_INFO, "testNothingRunsWhenClausesCarryIds: ok\n");
}

int main(int argc, char *argv[]) {
    MyMpi::init();
    Timer::init();
    Process::init(0);
    Random::init(rand(), rand());
    Logger::init(0, V5_DEBG);
    ProcessWideThreadPool::init(4);   // the GPU interface's round threads

    // First, before anything else opens OpenCL: the race is on the process's first use.
    testApiSourcesMakeConcurrently();
    testOwnPlugKnownAnswer();
    testHookWithOwnPlug();

    mgi::DeferredAPI api = mgi::initMGI();
    testMgiGpuBasics(api);
    testMgiGpuBudgetIsHard(api);
    testMgiGpuFreeReturnsTheMemory(api);
    testMgiGpuReportsARefusedCopy(api);
    testMgiGpuCountsTraffic(api);
    testMgiGpuWaitsWithoutSpinning(api);
    testMgiKnownAnswer(api);
    testSharedPlug(api);
    testFormulaClausesFromPayload();
    testRoundInputTakesEachClauseOnceInOrder();
    testRoundInputDropsTheOldestPastItsCap();
    testRoundInputDropsUnitsLast();
    testRoundInputLosesNothingUnderConcurrentUse();
    testPublisherOffersRefusedClausesAgain();
    testPublisherDropsTheOldestPastItsCap();
    testPublisherOffersAgainOnlyAfterAnExport();
    testPublisherSkipsALengthTheStoreRefused();
    testRefusedClausesWaitForSharingsNextExport(api);
    testPublishingLosesNothingUnderExports(api);
    testApiSourceMakesOnFirstUse(api);
    testInterfaceMakesNoApiWhenCreated(api);
    testGpapOffStaysIdle(api);
    testInterfaceInUseOnlyWithGpap(api);
    testGpapBuildsEngineOnce(api);
    testSharedClausesReachTheRoundInput(api);
    testRoundInputCapIsAnOption(api);
    testGpapRoundsRunBackToBack(api);
    testRoundsRestWhileTheJobIsSuspended(api);
    testGpapFindsFailedLiterals(api);
    testUnitsReachSharing(api);
    testFirstRoundFoldsOnlyUnitsTheFormulaLeavesFree(api);
    testAUnitAgainstTheRootEndsTheFolding(api);
    testOnlyNewSharedUnitsAreFolded(api);
    testSharedUnitsOverOtherVariablesAreLeftOut(api);
    testFixpointRunsAgainWhenTheRootGains(api);
    testProbeSecondsIsAnOption(api);
    testFixpointGoesOnAfterACut(api);
    testAnUnsatFixpointIsNotACut(api);
    testRoundStopsAfterAFailedStep(api);
    testEngineVersionMoves(api);
    testRoundRunsTheStrategiesInOrder(api);
    testFoundKeepsEachClauseOnce();
    testGpapWorkNames(api);
    testABadWorkListEndsGpap(api);
    testEmptyWorkIsTheControl(api);
    testLayerCountsWhatGoesInAndOut(api);
    testSummaryOnlyWhenTheRoundsDidSomething(api);
    testSharingMergesGpuClauses(api, false);
    testSharingMergesGpuClauses(api, true);
    testGpapFailsOnce(api);
    testEngineBuildsAndCloses(api);
    testGpapBuildsConcurrently();
    testGpapStopBeforeBuild(api);
    testGpapKeepsNoFormulaCopy(api);
    testInterfaceStopsWithoutWaiting(api);

    std::string dir = "instances";
    bool compare = false;
    for (int i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "--compare") compare = true;
        else dir = argv[i];
    }
    // Formulas under 2,048 clauses run the scalar kernels; the others the WAVE kernels.
    testMgiMatchesOwnPlug(api, dir + "/r3sat_200.cnf", 2, GPAP_MODE_SCALAR);
    testMgiMatchesOwnPlug(api, dir + "/r3unsat_200.cnf", 2, GPAP_MODE_SCALAR);
    testMgiMatchesOwnPlug(api, dir + "/r3unknown_10k.cnf", 1, GPAP_MODE_WAVE);
    // Structured instances, where probing finds clauses: 689, 567 and 5451 at width 2, 24 at width 1.
    testMgiMatchesOwnPlug(api, dir + "/incremental/entertainment08-1.cnf", 2, GPAP_MODE_SCALAR);
    testMgiMatchesOwnPlug(api, dir + "/incremental/towers05-10.cnf", 2, GPAP_MODE_SCALAR);
    testMgiMatchesOwnPlug(api, dir + "/incremental/roverg10-1.cnf", 2, GPAP_MODE_WAVE);
    testMgiMatchesOwnPlug(api, dir + "/incremental/roverg10-2.cnf", 1, GPAP_MODE_WAVE);

    // Last: it takes 1.25 GiB on the device, more than all the tests above together.
    testMgiGpuTakesTheDevicesLargestBuffer(api);
    testNothingRunsWhenClausesCarryIds(api);
    LOG(V2_INFO, "test_gpap_mgi: all tests passed\n");
    if (compare) compareSpeed(api, dir);
    MPI_Finalize();
    return 0;
}
