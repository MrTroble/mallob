#pragma once

#include "mgi/DeferredAPI.hpp"

class AlgoGPAP
{
    mgi::DeferredAPI &_mgi_api;

public:
    AlgoGPAP(mgi::DeferredAPI &mgiApi) : _mgi_api(mgiApi)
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
