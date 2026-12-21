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

// GPAP's engine for one job (github.com/yogevshalmon/gpap), on the GPU through MGI: the GPU plug (MgiGpu), GPAP's
// engine over the job's formula, and its root, the literals the formula's units and the units folded in since fix.
// Built once; closed for good when a step fails. Not thread-safe: the GPU clause interface's round thread makes
// every call.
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
        step = "reading the engine's root";   // what the formula's units fix, so that a feed folds none of it
        return readRoot();
    }

    // Feeds the engine a round's shared clauses (zero-terminated): the units among them that the root does not
    // hold go into the root at once (no upload), each once; *folded says how many. A unit counts only if its
    // variable is one of the formula's (GPAP refuses any other; sharing also brings clauses of later revisions).
    // A feed after one that folded units reads the root first when no strategy read it since (none is listed), so
    // that it folds no unit the root holds, implied ones included. Once the root conflicts, nothing more goes in.
    gpap_status feed(mgi::span<const int> clauses, int64_t *folded, const char *&step)
    {
        *folded = 0;
        if (!_e || _unsat) return GPAP_OK;
        if (_fed) {
            step = "reading the engine's root";
            const gpap_status st = readRoot();
            if (st != GPAP_OK) return st;
        }
        step = "reading the shared units";
        const int n = gpap_engine_num_vars(_e);
        std::vector<int32_t> units;
        size_t start = 0;
        for (size_t i = 0; i < clauses.size(); i++) {
            if (clauses[i] != 0) continue;
            const int len = (int) (i - start);
            bool known = len > 0;
            for (size_t j = start; j < i && known; j++) known = std::abs(clauses[j]) <= n;
            if (known && len == 1 && !holds(clauses[start])) units.push_back(clauses[start]);
            start = i + 1;
        }
        std::sort(units.begin(), units.end());
        units.erase(std::unique(units.begin(), units.end()), units.end());
        if (units.empty()) return GPAP_OK;
        step = "folding shared units";
        _version++;
        const gpap_status st = gpap_assume_units(_e, units.data(), (int32_t) units.size());
        if (st != GPAP_OK) return st;
        *folded = (int64_t) units.size();
        _fed = true;
        if (gpap_engine_flush_conflict(_e)) _unsat = true;
        return GPAP_OK;
    }

    // Reads the root from the engine; it moves the version when the root sets more literals than at the last read
    // (a strategy's GPAP call folds what it finds into the root).
    gpap_status readRoot()
    {
        std::vector<int8_t> root(2 * (size_t) gpap_engine_num_vars(_e), 0);
        if (!root.empty()) {
            const gpap_status st = gpap_engine_flushed_assignment(_e, root.data());
            if (st != GPAP_OK) return st;
        }
        int64_t set = 0;
        for (int8_t b : root) set += b != 0;
        if (set > _root_set) _version++;
        _root.swap(root);
        _root_set = set;
        _fed = false;   // the root holds what was fed
        return GPAP_OK;
    }
    // Whether the root, as last read, sets the literal true.
    bool holds(int lit) const
    {
        const size_t at = 2 * (size_t) (std::abs(lit) - 1) + (lit > 0 ? 0 : 1);
        return at < _root.size() && _root[at] != 0;
    }
    // The literals the root sets, as last read.
    int64_t rootSet() const { return _root_set; }
    // Whether the root conflicts: the formula is unsatisfiable, and there is nothing more to find.
    bool unsat() const { return _unsat; }
    void markUnsat() { _unsat = true; }
    // Moves whenever what the engine holds grows stronger: a fed unit the root did not hold, a root read that finds
    // more literals set. A strategy compares it with what it was when its own last run ended.
    int64_t version() const { return _version; }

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
    // The rows GPAP's last call used (0 once closed), and whether the plug waits for the GPU by polling.
    int32_t rows() const { return _e ? gpap_engine_k(_e) : 0; }
    bool polls() const { return _gpu && _gpu->pollsWhileWaiting(); }

private:
    std::unique_ptr<MgiGpu> _gpu;
    gpap_engine *_e = nullptr;
    int32_t _vars = 0;
    int64_t _clauses = 0;
    MgiGpu::Traffic _traffic;   // what MGI moved, kept when the plug closes
    std::vector<int8_t> _root;  // as last read: 2(v-1) set when v is true, 2(v-1)+1 when -v is
    int64_t _root_set = 0;      // the entries _root sets
    bool _fed = false;          // a feed folded units since the last root read
    bool _unsat = false;
    int64_t _version = 0;
};
