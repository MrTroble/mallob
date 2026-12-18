#pragma once

#include <functional>
#include <memory>
#include <mutex>

#include "mgi/DeferredAPI.hpp"

// MGI's API (an OpenCL context with its queues), made on first use. Making one takes ~0.5 s, which a
// job that never uses the GPU should not pay, and which held up mallob's main thread when every job
// made one as it was created.
// Several jobs of one process (the preprocessing actors of -mono-app=SATWITHPRE) may make theirs at
// the same time. PoCL then fails to find its platform ("Could not find full platform with devices!"),
// so the sources of a process make them one at a time.
class GpuApiSource
{
public:
    using Make = std::function<mgi::DeferredAPI &()>;

    // `make` hands out the API on the first get(); empty, the source makes its own with mgi::initMGI().
    explicit GpuApiSource(Make make) : _make(std::move(make)) {}

    // The API, made by the first call from any thread. Throws what making it throws; the next call
    // tries again.
    mgi::DeferredAPI &get()
    {
        std::call_once(_once, [this]() {
            std::lock_guard<std::mutex> lock(makingOne());
            if (_make) {
                _api = &_make();
                return;
            }
            #ifdef MALLOB_USE_GPU
            _owned.reset(new mgi::DeferredAPI(mgi::initMGI()));
            #endif
            _api = _owned.get();
        });
        return *_api;
    }

private:
    // Held while a source of this process makes its API.
    static std::mutex &makingOne()
    {
        static std::mutex m;
        return m;
    }

    Make _make;
    std::unique_ptr<mgi::DeferredAPI> _owned;
    mgi::DeferredAPI *_api = nullptr;
    std::once_flag _once;
};
