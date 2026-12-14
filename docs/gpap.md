# GPAP on MGI

[GPAP](https://github.com/yogevshalmon/gpap) is a GPU library for SAT. It runs unit propagation
on many partial assignments at once, one per GPU row. With that it finds clauses the formula
implies (units and binary clauses whose negation propagates to a conflict) and shortens given
clauses (vivification). Its C and C++ API takes a formula and returns clauses.

This integration runs GPAP's engine on MGI, mallob's GPU layer, so GPAP's GPU work goes through
the same `mgi::DeferredAPI` as mallob's own kernels.

## How it works

```
mallob process
 └─ mgi::DeferredAPI (OpenCL)
     ├─ mallob's own MGI kernels
     └─ MgiGpu  ←  GPAP engine
```

GPAP reaches the GPU only through `gpap::Gpu` (`<gpap/gpu_api.hpp>`): allocate, copy, read back, run
a kernel, report memory. [`MgiGpu`](../src/app/sat/gpap/mgi_gpu.hpp) implements it on MGI, and
`gpap::engine_create_on` turns one into an ordinary GPAP engine; GPAP needs nothing else from mallob.

- **Kernels.** `MgiGpu` loads GPAP's OpenCL kernel file, `bcp.cl`, with MGI's kernel loader and
  runs each kernel as an MGI task. Launch sizes and argument layout follow GPAP's launch rules
  (`<gpap/opencl_launch.hpp>`), the same rules as GPAP's own OpenCL plug.
- **Memory.** `MgiGpu` gets a memory budget when it is opened. It reports the budget to GPAP as a
  grant (`GpuMemory::GRANT`), less what it holds, and GPAP sizes its batches to fit. It refuses a
  buffer that would put what it holds past the budget, or one larger than 1 GiB, with an error GPAP
  reports, because MGI aborts the process on a failed allocation.
- **Ordering.** MGI's queue may run tasks out of order, and its transfers do not wait for queued
  tasks. So each launch waits for the previous one, and each transfer waits for the last launch.
- **Transfers.** Host copies go through one persistent 8 MiB host-visible buffer, because MGI's
  direct reads and writes of device memory leave a staging buffer behind each time.

## In mallob

`-gpap=1` (in a `MALLOB_USE_GPAP=1` build) gives each SAT job one GPAP engine over its formula. The
job's [`GpuClauseInterface`](../src/app/sat/job/gpu_clause_interface.hpp) runs a round every second:
the first round after the formula arrives makes the job's MGI API, opens `MgiGpu` with `-gpap-mem` MiB
and builds the engine, and every round [`AlgoGPAP`](../src/app/sat/job/algo_gpap.hpp) gets a page
of related clauses from MGI's pre-buffer, which holds what sharing brought. No algorithm uses them
yet: this is the base that algorithms build on. With `-gpap=0`, the default, the job never makes an MGI API. If GPAP cannot start
(no device, or an engine larger than `-gpap-mem`), the job logs why and goes on without it.

The log shows the start-up cost: `[GPAP] engine of <n> clauses over <v> variables built in <s> s
(MGI's API <s> s)`. MGI makes its context over every visible GPU and compiles the kernels for each,
so let mallob see only the GPU it should use (`CUDA_VISIBLE_DEVICES`). Known limits:
- Each MPI process that runs part of a job builds its own engine, with its own `-gpap-mem`.
- MGI never releases memory (its `freeObj` retains), so a job's buffers and OpenCL context stay on
  the GPU until the process ends: a process that runs many GPAP jobs grows on the GPU.
- With `-gpap=1`, the GPU's hook into clause sharing replaces cross-job sharing's (`-cjc`).
- MGI's pre-buffer keeps every shared clause, and each round searches all of them under a lock that
  sharing waits on: in runs of 20-50 s at 4 threads on a laptop, mallob's main thread stalled again
  and again, for up to 0.8 s. The pre-buffer grows for the whole run, and a page may repeat clauses.

## Build

GPAP comes in through CMake `FetchContent` (CMake 3.18 or later) at the commit pinned in
[CMakeLists.txt](../CMakeLists.txt), built as a static library without CUDA. To build against a
local GPAP checkout instead, add `-DFETCHCONTENT_SOURCE_DIR_GPAP=<path>`.

```bash
cmake --preset linux-release-gpu        # or by hand: -DMALLOB_USE_GPU=1 -DMALLOB_USE_GPAP=1
cmake --build build/linux-release-gpu -j --target test_gpap_mgi
```

MGI loads kernels at run time from the build directory: CMake copies MGI's and GPAP's kernels to
`<build>/mgi_kernel` and `<build>/gpap_kernel`, and `MALLOB_SUBPROC_DISPATCH_PATH` must name the
build directory (the presets set it).

Without a vendor OpenCL driver (WSL2 has none from NVIDIA), use PoCL's CUDA driver: in GPAP's checkout
(`build/linux-release-gpu/_deps/gpap-src`) run `scripts/setup_opencl.sh cuda` once, then
`source <(scripts/setup_opencl.sh env)` in the shell that runs mallob.

## Test

```bash
build/linux-release-gpu/test_gpap_mgi             # from the repository root
build/linux-release-gpu/test_gpap_mgi --compare   # also times both plugs on the same sweeps
```

[src/test/test_gpap_mgi.cpp](../src/test/test_gpap_mgi.cpp) checks:
- `MgiGpu` on its own (transfers past its bounce buffer, offsets, launches, the memory it grants);
- GPAP on `MgiGpu` against GPAP's own OpenCL plug on 7 formulas from `instances/`, requiring the
  same mined and vivified clauses;
- the job's side: the API made on first use, one at a time; the engine built once over the
  formula's clauses; each shared clause taken once; and a job's end that does not wait for a round.
