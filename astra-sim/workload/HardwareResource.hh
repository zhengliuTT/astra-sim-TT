/******************************************************************************
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*******************************************************************************/

// TODO: HardwareResource.hh should be moved to the system layer.

#ifndef __HARDWARE_RESOURCE_HH__
#define __HARDWARE_RESOURCE_HH__

#include "astra-sim/common/Logging.hh"
#include <cstdint>
#include <string>
#include <unordered_map>

#include "extern/graph_frontend/chakra/src/feeder_v3/et_feeder.h"

namespace AstraSim {

class HardwareResource {
  public:
    // channel_aware_comm: when false (default), a rank may have at most one
    // collective in flight, so every collective on a rank serializes even when
    // the DAG says they are independent. When true, the limit is one collective
    // per *channel*, where the channel is read from the node's
    // "ttsim_comm_channel" attribute and is expected to name a set of physical
    // links that can carry traffic independently (on the SC16 torus: "row" =
    // dim0, "col" = dim1, "pp" = dim2). Link contention between channels is
    // still resolved by the network backend; this only removes the artificial
    // one-collective-per-rank cap. Nodes must carry the attribute when this is
    // enabled -- there is no fallback channel, so a missing tag is an error
    // rather than a silent serialization.
    //
    // channel_aware_comp: the same idea for COMP nodes, over memory tiers
    // instead of links (the `tier_parallel` expert mode). When false (default),
    // a rank runs one COMP node at a time. When true, the limit is one COMP per
    // *memory channel*, read from the node's "ttsim_mem_channel" attribute
    // ("sram" | "dram"), so a SRAM-resident matmul and a DRAM-resident one can
    // be in flight together and the tiers' bandwidths add instead of blending.
    // Unlike the comm case an untagged COMP node is NOT an error: it keeps the
    // old exclusive semantics (blocks every channel), so only ETs that opt in
    // by tagging see any change.
    HardwareResource(uint32_t num_npus,
                     int sys_id = -1,
                     bool channel_aware_comm = false,
                     bool channel_aware_comp = false);
    ~HardwareResource() {
        auto logger = LoggerFactory::get_logger("HardwareResource");
        if (this->num_in_flight_cpu_ops != 0 ||
            this->num_in_flight_gpu_comm_ops != 0 ||
            this->num_in_flight_gpu_comp_ops != 0) {
            logger->critical(
                "!!!Hardware Resource sys.id={} has unreleased nodes!!!",
                this->sys_id);
        }
        for (auto node_id : cpu_ops_node) {
            logger->critical("CPU node id: {}", node_id);
        }
        for (auto node_id : gpu_ops_node) {
            logger->critical("GPU comp node id: {}", node_id);
        }
        for (auto node_id : gpu_comms_node) {
            logger->critical("GPU comm node id: {}", node_id);
        }
    }
    void occupy(const std::shared_ptr<Chakra::FeederV3::ETFeederNode> node);
    void release(const std::shared_ptr<Chakra::FeederV3::ETFeederNode> node);
    bool is_available(
        const std::shared_ptr<Chakra::FeederV3::ETFeederNode> node) const;
    void report();

    std::unordered_set<uint64_t> cpu_ops_node;
    std::unordered_set<uint64_t> gpu_ops_node;
    std::unordered_set<uint64_t> gpu_comms_node;

    const int sys_id;
    const bool channel_aware_comm;
    const bool channel_aware_comp;

    const uint32_t num_npus;
    uint32_t num_in_flight_cpu_ops;
    uint32_t num_in_flight_gpu_comp_ops;
    uint32_t num_in_flight_gpu_comm_ops;
    // Subset of num_in_flight_gpu_comp_ops holding no channel, i.e. running
    // with exclusive use of the compute resource. Only nonzero when
    // channel_aware_comp; without it every COMP op is exclusive by definition.
    uint32_t num_in_flight_comp_exclusive;

    uint64_t num_cpu_ops;
    uint64_t num_gpu_ops;
    uint64_t num_gpu_comms;

    uint64_t tics_cpu_ops;
    uint64_t tics_gpu_ops;
    uint64_t tics_gpu_comms;

  private:
    std::string comm_channel_of(
        const std::shared_ptr<Chakra::FeederV3::ETFeederNode> node) const;
    // Empty string when the node carries no "ttsim_mem_channel" attribute.
    std::string mem_channel_of(
        const std::shared_ptr<Chakra::FeederV3::ETFeederNode> node) const;

    // Only populated when channel_aware_comm. Sums to num_in_flight_gpu_comm_ops.
    std::unordered_map<std::string, uint32_t> in_flight_comm_per_channel;
    // Only populated when channel_aware_comp. Together with
    // num_in_flight_comp_exclusive, sums to num_in_flight_gpu_comp_ops.
    std::unordered_map<std::string, uint32_t> in_flight_comp_per_channel;
};

}  // namespace AstraSim

#endif /* __HARDWARE_RESOURCE_HH__ */
