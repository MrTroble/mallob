#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

#include "util/sys/threading.hpp"

// The GPU's input in a GPAP job: the clauses sharing brought since the GPU last took them. The job's
// main thread adds each broadcast and the GPU's thread takes everything at once, so each clause is
// taken once, oldest first. Either side holds the lock only to move vectors: adding never waits on the
// GPU's work. Past `capLits` literals waiting, clauses are dropped, and counted: units last (dropPastCap).
class GpapRoundInput {
public:
    struct Counts {
        int64_t clausesIn = 0, litsIn = 0;           // added
        int64_t clausesTaken = 0, litsTaken = 0;     // taken
        int64_t clausesDropped = 0, litsDropped = 0; // dropped at the cap before a take
    };

    explicit GpapRoundInput(size_t capLits) : _cap_lits((int64_t)capLits) {}

    // Zero-terminated clauses; a trailing clause without its 0 is left out.
    void add(std::vector<int> &&clauses) {
        size_t end = clauses.size();
        while (end > 0 && clauses[end - 1] != 0) end--;
        clauses.resize(end);
        Chunk chunk;
        for (int lit : clauses) (lit == 0 ? chunk.clauses : chunk.lits)++;
        if (chunk.clauses == 0) return;
        chunk.data = std::move(clauses);
        auto lock = _mtx.getLock();
        _counts.clausesIn += chunk.clauses;
        _counts.litsIn += chunk.lits;
        _waiting_lits += chunk.lits;
        _chunks.push_back(std::move(chunk));
        dropPastCap();
    }

    // Everything added since the last take, zero-terminated, oldest first.
    std::vector<int> take() {
        std::deque<Chunk> chunks;
        {
            auto lock = _mtx.getLock();
            chunks.swap(_chunks);
            for (const Chunk &c : chunks) {
                _counts.clausesTaken += c.clauses;
                _counts.litsTaken += c.lits;
            }
            _waiting_lits = 0;
        }
        size_t total = 0;
        for (const Chunk &c : chunks) total += c.data.size();
        std::vector<int> out;
        out.reserve(total);
        for (const Chunk &c : chunks) out.insert(out.end(), c.data.begin(), c.data.end());
        return out;
    }

    Counts counts() const {
        auto lock = _mtx.getLock();
        return _counts;
    }
    int64_t waitingLits() const {
        auto lock = _mtx.getLock();
        return _waiting_lits;
    }

private:
    struct Chunk {
        std::vector<int> data;   // zero-terminated clauses, those the cap has not dropped
        int64_t clauses = 0, lits = 0;
    };

    // Drops clauses while more than the cap waits, from the end of each broadcast, oldest first: a broadcast holds
    // its shortest clauses first, so its longest go. The units go only once nothing else waits: they are worth the
    // most to GPAP. Called with the lock held.
    void dropPastCap() {
        if (_waiting_lits <= _cap_lits) return;
        for (const bool units : {false, true})
            for (Chunk &c : _chunks) dropFrom(c, units);
        _chunks.erase(std::remove_if(_chunks.begin(), _chunks.end(), [](const Chunk &c) { return c.clauses == 0; }),
                      _chunks.end());
    }
    // Drops clauses from the chunk's end until the cap holds, or until a unit unless told to drop units too.
    void dropFrom(Chunk &c, bool units) {
        size_t end = c.data.size();
        while (_waiting_lits > _cap_lits && end > 0) {
            size_t start = end - 1;   // the last clause's 0, then its first literal
            while (start > 0 && c.data[start - 1] != 0) start--;
            const int64_t lits = end - 1 - start;
            if (lits == 1 && !units) break;
            end = start;
            c.clauses--;
            c.lits -= lits;
            _waiting_lits -= lits;
            _counts.clausesDropped++;
            _counts.litsDropped += lits;
        }
        if (end == c.data.size()) return;
        c.data.resize(end);
        c.data.shrink_to_fit();   // what waits is bounded, so its memory is too
    }

    const int64_t _cap_lits;
    mutable Mutex _mtx;
    std::deque<Chunk> _chunks;
    int64_t _waiting_lits = 0;
    Counts _counts;
};
