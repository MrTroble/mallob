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
  buffer that would put what it holds past the budget, or one larger than the device allows (the
  limit MGI reports, about a quarter of the memory), with an error GPAP reports, because MGI aborts
  the process on a failed allocation.
- **Ordering.** MGI's queue may run tasks out of order, and its transfers do not wait for queued
  tasks. So each launch waits for the previous one, and each transfer waits for the last launch.
- **Transfers.** Host copies go through one persistent 8 MiB host-visible buffer: MGI's direct reads
  and writes of device memory left a staging buffer behind each time (fixed in MGI since).
- **Waiting.** NVIDIA's OpenCL spins while it waits for a launch, taking a CPU core from the solvers. On
  NVIDIA `MgiGpu` polls the launch's status with 50 µs sleeps instead; other drivers wait themselves
  (PoCL's launches complete only while a thread waits on them).

## In mallob

`-gpap=1` (in a `MALLOB_USE_GPAP=1` build) gives each SAT job one GPAP engine over its formula and
runs the strategies `-gpap-work` lists, by default failed-literal probing: a literal whose unit
propagation runs into a conflict is false, so its negation is a unit clause for the job's sharing.

```bash
build/mallob -mono=<formula.cnf> -t=<threads> -gpap=1 -gpap-mem=8192
```

- **Rounds.** The job's [`GpuClauseInterface`](../src/app/sat/job/gpu_clause_interface.hpp) runs GPAP's
  rounds back to back on one thread. The first round after the formula arrives makes the job's MGI API,
  opens `MgiGpu` with `-gpap-mem` MiB and builds the engine. Every round gets the clauses sharing brought
  since the last one, each once ([`GpapRoundInput`](../src/app/sat/gpap/round_input.hpp); past
  `-gpap-input-lits` literals waiting, the oldest are dropped, units last, and counted). With nothing new
  to take, or while the job is suspended, the thread looks again 10 ms later.
- **Strategies.** [`AlgoGPAP`](../src/app/sat/job/algo_gpap.hpp) folds into the [engine](../src/app/sat/gpap/engine.hpp)'s
  root the shared units it does not hold yet, then runs the [strategies](../src/app/sat/gpap/strategy.hpp)
  `-gpap-work` lists, in order, one file each ([`GpapWork`](../src/app/sat/gpap/work.hpp)). `probe`, the
  default, runs GPAP's failed-literal fixpoint, at most `-gpap-probe-seconds` a call (10; 0: no limit),
  again while a cut call still finds units and once the root gained. An empty list searches nothing.
- **Out.** Each unit goes into sharing once, through the interface's output buffer. A clause that buffer
  refuses (sharing is exporting from it, or the bucket for its length is full) waits and is offered again
  after sharing's next export ([`GpapPublisher`](../src/app/sat/gpap/publisher.hpp)).

With `-gpap=0`, the default, the job never makes an MGI API. If GPAP cannot start (no device, an engine
larger than `-gpap-mem`, or a formula GPAP's packing does not hold), the job logs why and goes on
without it.

## Log and limits

The log shows the start-up cost (`[GPAP] engine of <n> clauses ... built in <s> s`) and what the rounds
run, a line per fixpoint call (`[GPAP] fixpoint: ...`), and what the layer did, every 10 s while it works
and at the job's end (`[GPAP] last 10.0 s: ...`, `[GPAP] in total over ...`): the clauses it took and
dropped, the GPU's time, share and rates, the fixpoints, the units found and folded, what went through
sharing, MGI's traffic, and the rounds' wall and CPU time.
MGI makes its context over every visible GPU and compiles the kernels for each, so let mallob see only
the GPU it should use (`CUDA_VISIBLE_DEVICES`). Known limits:
- Each MPI process that runs part of a job builds its own engine, with its own `-gpap-mem`; so does each
  solving stage of `-mono-app=SATWITHPRE`.
- MGI never releases its kernels, so each job's OpenCL context stays on the GPU until the process ends:
  a process that runs many GPAP jobs, as SATWITHPRE's stages do, grows on the GPU.
- With `-gpap=1`, the GPU's hook into clause sharing replaces cross-job sharing's (`-cjc`).
- GPAP stays off under proof production or on-the-fly checking: its units would carry no IDs.
- A GPAP call cannot be cancelled: a job that ends or is suspended during the engine's build or a fixpoint
  call keeps the GPU until the call returns (a fixpoint call: at most `-gpap-probe-seconds`, no bound with
  0). On MGI the budget is checked between launches, so a call can pass it by one launch.
- A GPAP build leaves out ReBaR, MGI's own GPU algorithm, and its test, `test_mgi_base`.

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
- the job's side: the API made on first use; the engine, built once; each shared clause taken once; the
  round's strategies, in order, and the control; probing, its budget and its reruns; a job's end that
  does not wait for a round; and the units found, through the post-buffer into sharing's merge.
