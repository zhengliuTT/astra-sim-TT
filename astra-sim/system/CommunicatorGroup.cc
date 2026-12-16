/******************************************************************************
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*******************************************************************************/

#include "astra-sim/system/CommunicatorGroup.hh"

#include <algorithm>

#include "astra-sim/system/CollectivePlan.hh"
#include "astra-sim/system/Sys.hh"

using namespace AstraSim;

CommunicatorGroup::CommunicatorGroup(int comm_group_id,
                                     std::vector<int> involved_NPUs,
                                     Sys* generator) {
    set_id(comm_group_id);
    this->involved_NPUs = involved_NPUs;
    this->generator = generator;
    std::sort(involved_NPUs.begin(), involved_NPUs.end());

    // -1 means the rank is not in the comm group.
    int position = -1;
    for (int i = 0; i < involved_NPUs.size(); ++i) {
        if (involved_NPUs[i] == generator->id) {
            position = i;
            break;
        }
    }
    pos_in_group = position;
}

CommunicatorGroup::~CommunicatorGroup() {
    for (auto cg : comm_plans) {
        CollectivePlan* cp = cg.second;
        delete cp;
    }
}

void CommunicatorGroup::set_id(int id) {
    // id 0 is reserved for the default comm group, which is all ranks.
    // CTRL+F "default communication group"
    assert(id > 0);
    this->id = id;
    this->num_streams = id * 1000000;
}

CollectivePlan* CommunicatorGroup::get_collective_plan(ComType comm_type, uint64_t workload_node_id) {
    // Cache per comm_type, except when this node has its own algorithm: two
    // collectives of the same type in one group then need different plans, and
    // sharing one silently gives every later collective the first one's
    // schedule (with the half-ring schedules that means duplicate message tags
    // on the same rank pair, whose completions mis-pair and abort the run with
    // "Node N is not dependancy free or already taken/released").
    const uint64_t plan_key_node =
        generator->collective_impl_lookup->has_per_node_impl(workload_node_id)
            ? workload_node_id
            : 0;
    const auto plan_key = std::make_pair(comm_type, plan_key_node);
    const auto cached = comm_plans.find(plan_key);
    if (cached != comm_plans.end()) {
        return cached->second;
    }

    if (static_cast<uint64_t>(generator->total_nodes) == involved_NPUs.size()) {
        LogicalTopology* logical_topology =
            generator->get_logical_topology(comm_type);
        std::vector<CollectiveImpl*> collective_implementation =
            generator->collective_impl_lookup->get_collective_impl(comm_type, workload_node_id);
        std::vector<bool> dimensions_involved(10, true);
        bool should_be_removed = false;
        comm_plans[plan_key] =
            new CollectivePlan(logical_topology, collective_implementation,
                               dimensions_involved, should_be_removed);
        return comm_plans[plan_key];
    } else {
        std::vector<CollectiveImpl*> collective_implementation =
            generator->collective_impl_lookup->get_collective_impl(comm_type, workload_node_id);
        if (collective_implementation.size() > 1) {
            // This means that everything fell through and we got a native collective that is multi-dimensional.
            // (Custom collective always assumes 1 dimension).
            // The current logic requires that, for a comm group that is smaller than the whole cluster,
            // we reduce everything to one dimension since the logical dimension no longer matches/matters.
            // When every dimension names the same algorithm (e.g. all "direct"), keep it; a mixed
            // list has no single answer for a group that ignores dimensions, so fall back to Ring.
            bool uniform = true;
            for (CollectiveImpl* impl : collective_implementation) {
                uniform = uniform && impl->type == collective_implementation.front()->type;
            }
            collective_implementation = std::vector<CollectiveImpl*>{
                uniform ? collective_implementation.front()
                        : new CollectiveImpl(CollectiveImplType::Ring)};
        }
        LogicalTopology* logical_topology = new RingTopology(
            RingTopology::Dimension::Local, generator->id, involved_NPUs);
        std::vector<bool> dimensions_involved(1, true);
        bool should_be_removed = true;
        comm_plans[plan_key] =
            new CollectivePlan(logical_topology, collective_implementation,
                               dimensions_involved, should_be_removed);
        return comm_plans[plan_key];
    }
    assert(false);
    return nullptr;
}

int CommunicatorGroup::get_position_in_group() {
    return pos_in_group;
}
