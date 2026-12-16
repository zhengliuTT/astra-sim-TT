/******************************************************************************
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*******************************************************************************/

#include "astra-sim/system/PolarisCompute.hh"

#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include <json/json.hpp>

using json = nlohmann::json;

namespace AstraSim {

PolarisCompute::PolarisCompute(const std::string& opstats_path)
    : opstats_path_(opstats_path) {
    std::ifstream in(opstats_path);
    if (!in) {
        throw std::runtime_error(
            "PolarisCompute: unable to open opstats JSON: " + opstats_path);
    }

    json root;
    in >> root;

    const double freq_mhz =
        root.contains("freq_MHz") ? root["freq_MHz"].get<double>() : 1000.0;

    if (!root.contains("operatorstats") || !root["operatorstats"].is_array()) {
        throw std::runtime_error(
            "PolarisCompute: missing operatorstats array in " + opstats_path);
    }

    size_t skipped = 0;
    for (const auto& op : root["operatorstats"]) {
        if (!op.contains("attrs") || !op["attrs"].contains("chakra_node_id")) {
            skipped++;
            continue;
        }
        const uint64_t node_id =
            op["attrs"]["chakra_node_id"].get<uint64_t>();

        double ideal_msecs = 0.0;
        if (op.contains("ideal_msecs") && !op["ideal_msecs"].is_null()) {
            ideal_msecs = op["ideal_msecs"].get<double>();
        } else if (op.contains("ideal_cycles") && freq_mhz > 0.0) {
            ideal_msecs =
                op["ideal_cycles"].get<double>() / freq_mhz / 1000.0;
        }

        // Keep nanosecond resolution. A 1 us floor used to force ~3200 tiny
        // elementwise ops to 1 us each (~3.2 ms fixed), washing out small DRAM
        // BW gaps (e.g. 2240 vs 2458 GB/s). Floor only at 1 ns so ASTRA still
        // advances time for zero-cost nodes.
        const uint64_t duration_ns = std::max<uint64_t>(
            1ull, static_cast<uint64_t>(std::llround(ideal_msecs * 1e6)));
        timings_ns_[node_id] = duration_ns;
    }

    if (timings_ns_.empty()) {
        throw std::runtime_error(
            "PolarisCompute: no chakra_node_id timings in " + opstats_path);
    }

    std::cout << "[Polaris] Loaded " << timings_ns_.size()
              << " COMP timings from " << opstats_path;
    if (skipped > 0) {
        std::cout << " (skipped " << skipped << " ops without chakra_node_id)";
    }
    std::cout << std::endl;
}

bool PolarisCompute::has_timing(uint64_t chakra_node_id) const {
    return timings_ns_.count(chakra_node_id) > 0;
}

uint64_t PolarisCompute::get_runtime_ns(uint64_t chakra_node_id) const {
    auto it = timings_ns_.find(chakra_node_id);
    if (it == timings_ns_.end()) {
        throw std::runtime_error(
            "PolarisCompute: no timing for chakra_node_id=" +
            std::to_string(chakra_node_id));
    }
    return it->second;
}

}  // namespace AstraSim
