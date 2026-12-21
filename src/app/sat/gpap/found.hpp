#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_set>
#include <vector>

// What GPAP's strategies found and the round has not handed on yet: zero-terminated clauses, literals ascending,
// each entailed by the formula, each kept once. Only the round thread uses it: a round's strategies add to it,
// and right after the round mallob's GPU hook takes what came and hands it to sharing.
class GpapFound
{
public:
    // Adds the clause lits[0..len) unless it was found before; true if it is new.
    bool add(const int *lits, size_t len)
    {
        std::vector<int> clause(lits, lits + len);
        std::sort(clause.begin(), clause.end());
        if (!_seen.insert(clause).second) return false;
        _waiting.insert(_waiting.end(), clause.begin(), clause.end());
        _waiting.push_back(0);
        return true;
    }
    // What was added since the last take.
    std::vector<int> take()
    {
        std::vector<int> out;
        out.swap(_waiting);
        return out;
    }

private:
    struct ClauseHash {
        size_t operator()(const std::vector<int> &clause) const
        {
            uint64_t h = 1469598103934665603ull;   // FNV-1a over the literals
            for (int lit : clause) h = (h ^ (uint32_t) lit) * 1099511628211ull;
            return (size_t) h;
        }
    };
    std::unordered_set<std::vector<int>, ClauseHash> _seen;   // every clause found
    std::vector<int> _waiting;                                // added since the last take
};
