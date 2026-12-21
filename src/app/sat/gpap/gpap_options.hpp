#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

// GPAP's options as plain structs, with no GPAP types, so that every build compiles them. mallob's GPU hook fills
// them from mallob's options (GpuClauseInterface::gpapOptions).

// Failed-literal probing (gpap/probe.hpp).
struct GpapProbeOptions {
    double seconds = 10;   // -gpap-probe-seconds: a fixpoint call's budget; 0 lets it finish
    int64_t probes = 0;    // tests: a probe budget for each call (0: only its seconds)
};

// What GPAP's rounds run, and how (AlgoGPAP).
struct GpapOptions {
    std::string work = "probe";   // -gpap-work: the strategies the rounds run, in order (gpapWorkNames)
    GpapProbeOptions probe;
};

// The strategies GPAP knows, by their names in -gpap-work.
inline const std::vector<std::string> &gpapStrategyNames()
{
    static const std::vector<std::string> names = {"probe"};
    return names;
}

// The strategies a -gpap-work list names, in order: comma-separated names, each one GPAP knows and none twice; an
// empty list names none. False, with *why, for a list that breaks one of those rules.
inline bool gpapWorkNames(const std::string &list, std::vector<std::string> *names, std::string *why)
{
    std::vector<std::string> named;
    const std::vector<std::string> &known = gpapStrategyNames();
    for (size_t start = 0; !list.empty();) {
        const size_t comma = list.find(',', start);
        const std::string name = list.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        if (name.empty()) {
            *why = "-gpap-work \"" + list + "\" has an empty name";
            return false;
        }
        if (std::find(known.begin(), known.end(), name) == known.end()) {
            *why = "GPAP has no strategy \"" + name + "\" (it has:";
            for (const std::string &k : known) *why += " " + k;
            *why += ")";
            return false;
        }
        if (std::find(named.begin(), named.end(), name) != named.end()) {
            *why = "-gpap-work lists \"" + name + "\" twice";
            return false;
        }
        named.push_back(name);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    if (names) *names = std::move(named);
    return true;
}
