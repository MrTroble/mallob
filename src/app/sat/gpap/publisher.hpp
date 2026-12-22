#pragma once

#include <cstddef>
#include <vector>

// GPAP's way out to sharing: it offers zero-terminated clauses to a store that may refuse one (mallob's
// post-buffer refuses a clause while sharing exports from it, or when the bucket for the clause's length
// is full). Only the store's next export can change that answer, so a refused clause waits and is
// offered again first after that export, and once a length is refused, the rest of that length wait
// without an offer. Past `capInts` waiting, the oldest refused ones are dropped. Not thread-safe: one
// thread publishes.
class GpapPublisher {
public:
    explicit GpapPublisher(size_t capInts) : _cap_ints(capInts) {}

    // Offers what waits (if the store exported since its last refusal), then `found`. `exports` is the
    // store's export count so far; `tryAdd(int *lits, int len)` returns whether the store took the clause.
    template <class TryAdd> void publish(std::vector<int> &&found, long exports, TryAdd tryAdd) {
        const bool retry = exports != _exports_at_refusal;
        if (found.empty() && (_waiting.empty() || !retry)) return;
        std::vector<int> all;
        if (retry) all.swap(_waiting);
        all.insert(all.end(), found.begin(), found.end());
        std::vector<bool> refused;   // by clause length, in this call
        size_t start = 0;
        for (size_t i = 0; i < all.size(); i++) {
            if (all[i] != 0) continue;
            const size_t len = i - start;
            if (len >= refused.size()) refused.resize(len + 1, false);
            if (!refused[len] && tryAdd(all.data() + start, (int)len)) {
                _accepted++;
            } else {
                if (!refused[len]) {
                    refused[len] = true;
                    _refusals++;
                    _exports_at_refusal = exports;
                }
                _waiting.insert(_waiting.end(), all.begin() + start, all.begin() + i + 1);
            }
            start = i + 1;
        }
        size_t cut = 0;
        while (_waiting.size() - cut > _cap_ints) {
            while (_waiting[cut] != 0) cut++;
            cut++;
            _dropped++;
        }
        _waiting.erase(_waiting.begin(), _waiting.begin() + cut);
    }

    long accepted() const { return _accepted; }   // clauses the store took
    long refusals() const { return _refusals; }   // times it refused one
    long dropped() const { return _dropped; }     // refused clauses dropped at the cap
    size_t waitingInts() const { return _waiting.size(); }

private:
    const size_t _cap_ints;
    std::vector<int> _waiting;   // refused clauses, zero-terminated, oldest first
    long _exports_at_refusal = -1;   // the store's export count at the last refusal
    long _accepted = 0, _refusals = 0, _dropped = 0;
};
