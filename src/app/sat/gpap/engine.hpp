#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <utility>
#include <vector>

#include <gpap/gpap.h>
#include <gpap/gpu_api.hpp>

#include "app/sat/gpap/mgi_gpu.hpp"
#include "mgi/DeferredAPI.hpp"

// GPAP's engine for one job (github.com/yogevshalmon/gpap), on the GPU through MGI: the GPU plug (MgiGpu) and
// GPAP's engine over the job's formula. Built once; closed for good when a step fails. Not thread-safe: the GPU
// clause interface's round thread makes every call.
class GpapEngine
{
public:
    GpapEngine() = default;
    GpapEngine(const GpapEngine &) = delete;
    GpapEngine &operator=(const GpapEngine &) = delete;
    ~GpapEngine() { close(); }

    // Opens the GPU through `api`, with `memBytes` of its memory, and builds GPAP's engine over `formula`'s
    // zero-terminated clauses (an empty clause is left out: the solvers find it at once). `step` names the step
    // under way; a step that fails returns its status, and gpap_last_error() says why. It may also throw: MGI's
    // kernel loader lets OpenCL's exceptions through, and a large formula's copies may not fit in memory.
    gpap_status build(mgi::DeferredAPI &api, size_t memBytes, std::vector<int> &&formula, const char *&step)
    {
        step = "reading the formula";
        std::vector<int32_t> lits, lens;
        lits.reserve(formula.size());
        lens.reserve(std::count(formula.begin(), formula.end(), 0));
        int32_t vars = 0, len = 0;
        for (int lit : formula) {
            if (lit != 0) {
                lits.push_back(lit);
                vars = std::max(vars, std::abs(lit));
                len++;
            } else if (len > 0) {
                lens.push_back(len);
                len = 0;
            }
        }
        std::vector<int>().swap(formula);
        step = "opening the GPU through MGI";
        gpap_status st = MgiGpu::open(api, memBytes, &_gpu);
        if (st != GPAP_OK) return st;
        step = "building the engine";
        std::unique_ptr<gpap_formula, void (*)(gpap_formula *)> f(nullptr, gpap_formula_free);
        gpap_formula *made = nullptr;
        st = gpap_formula_from_clauses(vars, lits.data(), lens.data(), (int32_t) lens.size(), &made);
        f.reset(made);   // freed when built: the engine copies what it needs
        if (st == GPAP_OK) st = gpap::engine_create_on(f.get(), nullptr, _gpu->share(), &_e);
        if (st != GPAP_OK) return st;
        _vars = vars;
        _clauses = (int64_t) lens.size();
        return GPAP_OK;
    }

    // Frees the engine and the plug; traffic() still says what MGI moved.
    void close()
    {
        gpap_engine_free(_e);
        _e = nullptr;
        if (_gpu) _traffic = _gpu->traffic();
        _gpu.reset();
    }
    bool open() const { return _e != nullptr; }
    gpap_engine *handle() const { return _e; }

    // The formula's variables and clauses, as the engine holds them.
    int32_t vars() const { return _vars; }
    int64_t clauses() const { return _clauses; }
    // What MGI holds on the GPU for the engine (0 once it closed).
    int64_t deviceBytes() const { return _gpu ? _gpu->deviceBytes() : 0; }
    // What MGI moved for the engine so far, also once it closed.
    MgiGpu::Traffic traffic() const { return _gpu ? _gpu->traffic() : _traffic; }

private:
    std::unique_ptr<MgiGpu> _gpu;
    gpap_engine *_e = nullptr;
    int32_t _vars = 0;
    int64_t _clauses = 0;
    MgiGpu::Traffic _traffic;   // what MGI moved, kept when the plug closes
};
