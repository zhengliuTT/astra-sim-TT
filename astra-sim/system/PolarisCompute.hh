/******************************************************************************
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*******************************************************************************/

#ifndef __POLARIS_COMPUTE_HH__
#define __POLARIS_COMPUTE_HH__

#include <cstdint>
#include <string>
#include <unordered_map>

namespace AstraSim {

/**
 * Polaris compute backend for ASTRA-sim.
 *
 * COMP node runtimes come from a Polaris opstats JSON (standalone polaris.py
 * output). ASTRA-sim uses those times for compute and its own NI for network.
 *
 * Expected opstats schema (Polaris dump_stats JSON):
 *   {
 *     "freq_MHz": 1280,
 *     "operatorstats": [
 *       {"ideal_msecs": 0.12, "attrs": {"chakra_node_id": 10}, ...},
 *       ...
 *     ]
 *   }
 */
class PolarisCompute {
  public:
    explicit PolarisCompute(const std::string& opstats_path);

    bool has_timing(uint64_t chakra_node_id) const;
    // Runtime in nanoseconds for the given Chakra COMP node id.
    uint64_t get_runtime_ns(uint64_t chakra_node_id) const;

    size_t size() const {
        return timings_ns_.size();
    }
    const std::string& path() const {
        return opstats_path_;
    }

  private:
    std::string opstats_path_;
    std::unordered_map<uint64_t, uint64_t> timings_ns_;
};

}  // namespace AstraSim

#endif /* __POLARIS_COMPUTE_HH__ */
