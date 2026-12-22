#pragma once

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "app/sat/gpap/gpap_options.hpp"
#include "app/sat/gpap/probe.hpp"
#include "app/sat/gpap/strategy.hpp"

class InterfaceTestAlgoGPAP;

// The strategies GPAP's rounds run, in the order -gpap-work lists them, and their counts.
class GpapWork
{
    friend InterfaceTestAlgoGPAP;   // test_gpap_mgi.cpp: test strategies in place of these

public:
    // Each strategy's counts; one that is not part of the work counts nothing.
    struct Stats {
        GpapProbe::Stats probe;
    };

    // The strategies options.work lists (gpapWorkNames), or none if the list is not one: error() then says why.
    explicit GpapWork(const GpapOptions &options)
    {
        std::vector<std::string> names;
        if (!gpapWorkNames(options.work, &names, &_error)) return;
        for (const std::string &name : names) {
            if (name == "probe") {
                auto probe = std::make_unique<GpapProbe>(options.probe);
                _probe = probe.get();
                _order.push_back(std::move(probe));
            }
        }
    }
    // Why the list it was given is not one; empty if it is.
    const std::string &error() const { return _error; }
    // What the rounds run, for the log.
    std::string describe() const
    {
        if (_order.empty()) return "nothing (-gpap-work is empty: the engine is built and fed, and nothing is searched)";
        std::string out;
        for (const auto &s : _order) {
            if (!out.empty()) out += ", then ";
            out += s->name();
            if (s.get() == _probe && _probe->options().seconds > 0) {
                char budget[64];
                snprintf(budget, sizeof budget, " (at most %.1f s a call)", _probe->options().seconds);
                out += budget;
            } else if (s.get() == _probe) {
                out += " (calls run to their end)";
            }
        }
        return out;
    }

    const std::vector<std::unique_ptr<GpapStrategy>> &strategies() const { return _order; }
    // Failed-literal probing, if it is part of the work.
    const GpapProbe *probe() const { return _probe; }
    Stats stats() const
    {
        Stats s;
        if (_probe) s.probe = _probe->stats();
        return s;
    }

private:
    std::vector<std::unique_ptr<GpapStrategy>> _order;
    GpapProbe *_probe = nullptr;
    std::string _error;
};
