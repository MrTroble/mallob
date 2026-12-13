#pragma once

#include <functional>
#include <vector>

#include "mgi/DeferredAPI.hpp"

class AlgoGPAP
{
    std::function<mgi::DeferredAPI &()> _mgi_api; // MGI's API, made when first asked for

public:
    AlgoGPAP(std::function<mgi::DeferredAPI &()> mgiApi) : _mgi_api(std::move(mgiApi))
    {
    }

    // DIMACS CNF input
    inline void pushClausesToGpu(mgi::span<const int> values) {

    }

    // DIMACS CNF output
    inline std::vector<int> pullResolveFromGPU()
    {
        return {};
    }
};
