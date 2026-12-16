/******************************************************************************
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*******************************************************************************/

// TODO: HardwareResource.cc should be moved to the system layer.

#include "astra-sim/workload/HardwareResource.hh"

using namespace std;
using namespace AstraSim;
using namespace Chakra;

typedef ChakraProtoMsg::NodeType ChakraNodeType;

HardwareResource::HardwareResource(uint32_t num_npus,
                                   int sys_id,
                                   bool channel_aware_comm,
                                   bool channel_aware_comp)
    : num_npus(num_npus),
      num_in_flight_cpu_ops(0),
      num_in_flight_gpu_comm_ops(0),
      num_in_flight_gpu_comp_ops(0),
      num_in_flight_comp_exclusive(0),
      sys_id(sys_id),
      channel_aware_comm(channel_aware_comm),
      channel_aware_comp(channel_aware_comp) {

    num_cpu_ops = 0;
    num_gpu_ops = 0;
    num_gpu_comms = 0;

    tics_cpu_ops = 0;
    tics_gpu_ops = 0;
    tics_gpu_comms = 0;

    // cpu_ops_node = NULL;
    // gpu_ops_node = NULL;
    // gpu_comms_node = NULL;
}

string HardwareResource::comm_channel_of(
    const shared_ptr<Chakra::FeederV3::ETFeederNode> node) const {
    if (!node->has_attr("ttsim_comm_channel")) {
        auto logger = LoggerFactory::get_logger("HardwareResource");
        logger->critical(
            "concurrent-comm-channels is enabled but comm node id={} name={} "
            "has no ttsim_comm_channel attribute. Tag every COMM node in the "
            "execution trace, or the channel it belongs to would have to be "
            "guessed.",
            node->id(), node->name());
        exit(EXIT_FAILURE);
    }
    return node->get_attr<string>("ttsim_comm_channel");
}

string HardwareResource::mem_channel_of(
    const shared_ptr<Chakra::FeederV3::ETFeederNode> node) const {
    if (!node->has_attr("ttsim_mem_channel")) {
        return "";
    }
    return node->get_attr<string>("ttsim_mem_channel");
}

void HardwareResource::occupy(
    const shared_ptr<Chakra::FeederV3::ETFeederNode> node) {
    if (node->is_cpu_op()) {
        assert(num_in_flight_cpu_ops == 0);
        ++num_in_flight_cpu_ops;
        ++num_cpu_ops;
        cpu_ops_node.emplace(node->id());
    } else {
        if (node->type() == ChakraNodeType::COMP_NODE) {
            const string channel =
                channel_aware_comp ? mem_channel_of(node) : "";
            if (channel.empty()) {
                assert(num_in_flight_gpu_comp_ops == 0);
                ++num_in_flight_comp_exclusive;
            } else {
                assert(num_in_flight_comp_exclusive == 0);
                assert(in_flight_comp_per_channel[channel] == 0);
                ++in_flight_comp_per_channel[channel];
            }
            ++num_in_flight_gpu_comp_ops;
            ++num_gpu_ops;
            // gpu_ops_node = node;
            gpu_ops_node.emplace(node->id());
        } else {
            if (node->type() == ChakraNodeType::COMM_RECV_NODE) {
                return;
            }
            if (channel_aware_comm) {
                const string channel = comm_channel_of(node);
                assert(in_flight_comm_per_channel[channel] == 0);
                ++in_flight_comm_per_channel[channel];
            } else {
                assert(num_in_flight_gpu_comm_ops == 0);
            }
            ++num_in_flight_gpu_comm_ops;
            ++num_gpu_comms;
            // gpu_comms_node = node;
            gpu_comms_node.emplace(node->id());
        }
    }
}

void HardwareResource::release(
    const shared_ptr<Chakra::FeederV3::ETFeederNode> node) {
    if (node->is_cpu_op()) {
        --num_in_flight_cpu_ops;
        assert(num_in_flight_cpu_ops == 0);
        this->cpu_ops_node.erase(node->id());
    } else {
        if (node->type() == ChakraNodeType::COMP_NODE) {
            --num_in_flight_gpu_comp_ops;
            const string channel =
                channel_aware_comp ? mem_channel_of(node) : "";
            if (channel.empty()) {
                --num_in_flight_comp_exclusive;
                assert(num_in_flight_gpu_comp_ops == 0);
                assert(num_in_flight_comp_exclusive == 0);
            } else {
                --in_flight_comp_per_channel[channel];
                assert(in_flight_comp_per_channel[channel] == 0);
            }
            this->gpu_ops_node.erase(node->id());
        } else {
            if (node->type() == ChakraNodeType::COMM_RECV_NODE) {
                return;
            }
            --num_in_flight_gpu_comm_ops;
            if (channel_aware_comm) {
                const string channel = comm_channel_of(node);
                --in_flight_comm_per_channel[channel];
                assert(in_flight_comm_per_channel[channel] == 0);
            } else {
                assert(num_in_flight_gpu_comm_ops == 0);
            }
            this->gpu_comms_node.erase(node->id());
        }
    }
}

bool HardwareResource::is_available(
    const shared_ptr<Chakra::FeederV3::ETFeederNode> node) const {
    if (node->is_cpu_op()) {
        if (num_in_flight_cpu_ops == 0) {
            return true;
        } else {
            return false;
        }
    } else {
        if (node->type() == ChakraNodeType::COMP_NODE) {
            if (!channel_aware_comp) {
                return num_in_flight_gpu_comp_ops == 0;
            }
            const string channel = mem_channel_of(node);
            if (channel.empty()) {
                // Untagged: exclusive, as without the flag.
                return num_in_flight_gpu_comp_ops == 0;
            }
            if (num_in_flight_comp_exclusive != 0) {
                return false;
            }
            const auto it = in_flight_comp_per_channel.find(channel);
            return it == in_flight_comp_per_channel.end() || it->second == 0;
        } else {
            if (node->type() == ChakraNodeType::COMM_RECV_NODE) {
                return true;
            }
            if (channel_aware_comm) {
                const auto it =
                    in_flight_comm_per_channel.find(comm_channel_of(node));
                return it == in_flight_comm_per_channel.end() ||
                       it->second == 0;
            }
            return num_in_flight_gpu_comm_ops == 0;
        }
    }
}

void HardwareResource::report() {
    cout << "num_cpu_ops: " << num_cpu_ops << endl;
    cout << "num_gpu_ops: " << num_gpu_ops << endl;
    cout << "num_gpu_comms: " << num_gpu_comms << endl;

    cout << "tics_cpu_ops: " << tics_cpu_ops << endl;
    cout << "tics_gpu_ops: " << tics_gpu_ops << endl;
    cout << "tics_gpu_comms: " << tics_gpu_comms << endl;
}
