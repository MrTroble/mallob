#pragma once

#include <memory>
#include <vector>

#include "app/sat/gpap/gpap_options.hpp"
#include "app/sat/gpap/probe.hpp"
#include "app/sat/gpap/strategy.hpp"

class InterfaceTestAlgoGPAP;

// The strategies GPAP's rounds run, in order, and their counts. For now the work is failed-literal probing.
class GpapWork
{
    friend InterfaceTestAlgoGPAP;   // test_gpap_mgi.cpp: test strategies in place of these

public:
    // Each strategy's counts; one that is not part of the work counts nothing.
    struct Stats {
        GpapProbe::Stats probe;
    };

    explicit GpapWork(const GpapOptions &options)
    {
        auto probe = std::make_unique<GpapProbe>(options.probe);
        _probe = probe.get();
        _order.push_back(std::move(probe));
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
};
